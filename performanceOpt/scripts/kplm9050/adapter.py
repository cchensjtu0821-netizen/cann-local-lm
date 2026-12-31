from pathlib import Path
p=Path('/home/admin/kplm_random_1b/custom9050/tools/platform/kirin9050/ops/impl/custom/kplm_w4_gemv.py')
s=(p.parent/'dynamic'/p.name).read_text()
s=s.replace('    code_channel = get_code_channel', '''    a=os.path.join(os.environ['ASCEND_HOME_PATH'],'x86_64-linux','asc')
    options += ['-I'+os.path.join(a,d) for d in ['include','impl','include/basic_api','include/adv_api','include/interface','impl/basic_api','include/adv_api/kernel_tiling','impl/adv_api','impl/utils','']]
    options += ['-I'+os.path.join(os.environ['ASCEND_HOME_PATH'],'include'),'-std=c++17']
    options += ["-I/home/admin/cann-local-lm/performanceOpt/scripts/kplm9050/compat"]
    code_channel = get_code_channel''')
p.write_text(s)
