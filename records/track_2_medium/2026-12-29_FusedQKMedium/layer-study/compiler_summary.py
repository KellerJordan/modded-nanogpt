"""Static counts from an Inductor wrapper. Do not export paths, code, or device details."""
import re,ast
from collections import Counter
def summarize(code):
    tree=ast.parse(code)
    e=Counter()
    stages=[]
    for f in ast.walk(tree):
        if not isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef)) or f.name!='call':continue
        for n in ast.walk(f):
            if not isinstance(n,ast.Call):continue
            name=ast.unparse(n.func)
            if name.endswith('.run') and 'triton' in name:
                e['triton_calls']+=1
                if 'select_backward' in name:e['select_back']+=1
                if 'slice_backward' in name:e['slice_back']+=1
                if 'clone' in name or 'copy' in name:e['clone_copy']+=1
                if re.fullmatch('triton_[a-zA-Z0-9_]+[.]run',name):
                    stages.append(name[:-4][:164])
            elif name.startswith('empty_strided_cuda'):
                e['cuda_empty']+=1
            elif name.endswith('reinterpret_tensor'):
                e['reinterprets']+=1
            elif name.endswith('.copy_'):
                e['copy_calls']+=1
            elif 'medium_rope' in name:
                e['custom_transform']+=1
            elif 'flash' in name:
                e['flash']+=1
            elif name.startswith('extern_kernels.'):
                e['extern']+=1
    return dict(counts=dict(e),triton=stages)
if __name__=='__main__':
    test=summarize("def call(a):\n b=empty_strided_cuda((10,), (1,), 0)\n triton_poi_fused_select_backward_4.run(a,b)\n c=torch.ops.medium_rope.forward.default(b)\n d.copy_(b)")
    assert test==dict(counts=dict(cuda_empty=1,triton_calls=1,select_back=1,custom_transform=1,copy_calls=1),triton=['triton_poi_fused_select_backward_4'])
    print('PASS test wrapper classification')
