"""Replace the attention library boundary with explicit GQA reductions for T=1."""
import sys
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh


def rewrite(path):
    model = onnx.load(path)
    g = model.graph
    old = list(g.node)
    assert old[63].op_type == 'Mul' and old[76].op_type == 'Add'
    assert old[38].output[0] == 'delta_k' and old[72].output[0] == 'delta_v'
    assert old[69].op_type == 'Softmax'
    new = []

    def op(kind, name, *xs, **attrs):
        new.append(h.make_node(kind, list(xs), [name], name='gqa_' + kind + '_' + name, **attrs))
        return name

    def const(name, values):
        g.initializer.append(nh.from_array(np.asarray(values, dtype=np.int64), name))
        return name

    # One KV head is shared by two Q heads. Last slot holds the current position.
    q = op('Reshape', 'q4', old[63].output[0], const('q_shape', [6, 2, 1, 128]))
    kv_shape = const('kv_shape', [6, 1, 257, 128])
    k = op('Reshape', 'k4', op('Concat', 'all_k', 'past_k', 'delta_k', axis=2), kv_shape)
    v = op('Reshape', 'v4', op('Concat', 'all_v', 'past_v', 'delta_v', axis=2), kv_shape)
    # Separate the two queries per KV head to avoid a two-sided broadcast,
    # which otherwise places both multiplies in CPUCL on this OMG version.
    def pair(x):
        names = [x + '_a', x + '_b']
        new.append(h.make_node('Split', [x, 'pair_sizes'], names, name='pair_' + x, axis=1))
        return names

    const('pair_sizes', [1, 1])
    ax3 = const('axis3', [3])
    dots = op('Concat', 'dots', *[op('ReduceSum', 'dot_'+t, op('Mul', 'qk_'+t, t, k),
                                       ax3, keepdims=1) for t in pair(q)], axis=1)
    bias = op('Reshape', 'bias4', 'mask', const('mask_shape', [1, 1, 257, 1]))
    scores = op('Add', 'scores', dots, bias)
    peak = op('ReduceMax', 'peak', scores, axes=[2], keepdims=1)
    ex = op('Exp', 'unscaled', op('Sub', 'center', scores, peak))
    ax = const('axis2', [2])
    denom = op('ReduceSum', 'denom', ex, ax, keepdims=1)
    probs = op('Div', 'prob', ex, denom)
    y = op('Concat', 'context', *[op('ReduceSum', 'out_'+t, op('Mul', 'weighted_'+t, v, t),
                                      ax, keepdims=1) for t in pair(probs)], axis=1)
    op('Reshape', old[76].output[0], y, const('out_shape', [1, 6, 2, 128]))
    nodes = old[:39] + old[40:64] + old[71:73] + new + old[77:]
    used = {x for z in nodes for x in z.input}
    init = [z for z in g.initializer if z.name in used]
    del g.node[:]
    g.node.extend(nodes)
    del g.initializer[:]
    g.initializer.extend(init)
    del g.value_info[:]
    onnx.save(model, path)


if __name__ == '__main__':
    rewrite(sys.argv[1])
