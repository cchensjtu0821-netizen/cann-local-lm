"""Complete the missing 510B case in our isolated tool copy, following
9.3's generic ELF case. Keep the Kirin target and dav-l510 unchanged."""
from pathlib import Path
p=Path('/home/admin/kplm_random_1b/custom9050/tools/tools_ascendc/package/python/tbe/tvm/runtime/cce_runtime.py')
s=Path('/home/admin/performanceOpt/outputs/kirin9050_omg/tools/tools_ascendc/package/python/tbe/tvm/runtime/cce_runtime.py').read_text()
src='        title_dict = _get_kernel_magic_ascend_310B(aicore_type, mix)\n    return title_dict'
assert s.count(src)==1
p.write_text(s.replace(src,'''        title_dict = _get_kernel_magic_ascend_310B(aicore_type, mix)
    elif PLATFORM_JSON_INFO.get_kernel_magic() == "Ascend510B" and short_soc_version.lower() == "kirin9050":
        title_dict = {"magic": "RT_DEV_BINARY_MAGIC_ELF"}
    else:
        raise ValueError((short_soc_version, PLATFORM_JSON_INFO.get_kernel_magic()))
    return title_dict'''))
