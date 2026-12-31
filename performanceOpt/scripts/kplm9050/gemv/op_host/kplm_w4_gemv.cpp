#include "kit_registration.h"

#include "kplm_w4_gemv_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

    KplmW4GemvTilingData tiling;
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* sc = context->GetInputShape(2);
    if (!x || !w || !sc) return ge::GRAPH_FAILED;
    const auto& xs=x->GetStorageShape();
    const auto& ws=w->GetStorageShape();
    const auto& ss=sc->GetStorageShape();
    if ((xs.GetDimNum()!=2 && xs.GetDimNum()!=3) || ws.GetDimNum()!=2 || ss.GetDimNum()!=2) return ge::GRAPH_FAILED;
    int64_t k=xs.GetDim(xs.GetDimNum()-1), n=ws.GetDim(0);
    if (xs.GetShapeSize()!=k || k<128 || k>8192 || k%128 || n<128 || n>262144 || n%128 ||
        ws.GetDim(1)!=k/2 || ss.GetDim(0)!=n || ss.GetDim(1)!=k/128) return ge::GRAPH_FAILED;
    tiling.set_k(k);
    tiling.set_n(n);
    context->SetBlockDim(4);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    const auto* w=context->GetInputShape(1);
    if (!w || !x1_shape || !y_shape || w->GetDimNum()!=2 || (x1_shape->GetDimNum()!=2 && x1_shape->GetDimNum()!=3)) return GRAPH_FAILED;
    *y_shape = *x1_shape;
    y_shape->SetDim(x1_shape->GetDimNum()-1,w->GetDim(0));
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0,ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}


namespace ops {
class KplmW4Gemv : public OpDef {
public:
    explicit KplmW4Gemv(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("packed")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Input("scales")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9050");

    }
};

OP_ADD(KplmW4Gemv);
}
