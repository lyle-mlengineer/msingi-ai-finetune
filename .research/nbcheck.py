import json, ast
nb = json.load(open('notebooks/sauti_sheng_finetune_t4.ipynb'))
BS = chr(92)
bad = 0
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    src = ''.join(c['source'])
    keep, cont = [], False
    for line in src.split('\n'):
        if cont:
            cont = line.rstrip().endswith(BS)
            continue
        if line.strip().startswith(('!', '%')):
            cont = line.rstrip().endswith(BS)
            continue
        keep.append(line)
    try:
        ast.parse('\n'.join(keep))
    except SyntaxError as e:
        bad += 1
        print('cell', i, e.msg, 'line', e.lineno)
print('cells', len(nb['cells']), 'syntax errors:', bad)
