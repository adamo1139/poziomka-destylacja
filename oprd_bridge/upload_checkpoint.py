"""Upload a completed HF export directly from the rig, without copying weights."""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, CommitOperationAdd
from safetensors import safe_open


def prepare(checkpoint, repo_id):
    checkpoint = Path(checkpoint)
    for required in ('checkpoint_complete', 'model.safetensors', 'config.json', 'tokenizer.json'):
        if not (checkpoint / required).is_file():
            raise FileNotFoundError(checkpoint / required)
    routers = 0
    with safe_open(checkpoint / 'model.safetensors', framework='pt') as weights:
        for name in weights.keys():
            dtype = weights.get_slice(name).get_dtype()
            router = '.mlp.gate.' in name
            if router:
                routers += 1
                if dtype != 'F32':
                    raise ValueError(f'Router must be FP32: {name} ({dtype})')
            elif dtype.startswith(('F', 'BF')) and dtype != 'BF16':
                raise ValueError(f'Expected BF16 weight: {name} ({dtype})')
    if not routers:
        raise ValueError('No router weights found')
    args = json.loads((checkpoint.parent / 'args.json').read_text())
    step = int(checkpoint.name.removeprefix('step_'))
    rows = [json.loads(line) for line in (checkpoint.parent / 'metrics.jsonl').read_text().splitlines()]
    train = next(r for r in reversed(rows) if r['step'] == step and not r.get('eval'))
    evaluation = next((r for r in reversed(rows) if r['step'] == step and r.get('eval')), None)
    settings = {k: args[k] for k in ('steps', 'lr', 'warmup', 'lr_schedule', 'global_batch_size',
                'samples', 'max_new_tokens', 'max_seq_len', 'rank', 'layers') if k in args}
    summary = {'checkpoint_step': step, 'settings': settings, 'train': train, 'eval': evaluation}
    card = f'''---
language:
- pl
library_name: transformers
pipeline_tag: text-generation
tags:
- experimental
- oprd
- distillation
- moe
---
# {repo_id.split('/')[-1]}

Experimental Poziomka checkpoint after {step} optimizer updates of OPRD-Bridge
representation distillation. Student: `poziomka_instruct_eksperyment_bieg15_5214.`.
Teacher: `instruktor-lotnictwa-7B-2-hf`. Training used a previously trained bridge.

The objective matches intermediate representations through a rank-{args['rank']}
bridge; it does not include a token-level OPD/KL loss. The router, LM head and
final norm were frozen. Weights are BF16 except MoE routers, exported as FP32.
This is a weights-only export, without optimizer, scheduler or RNG state.

## Training

- Global batch: {args['global_batch_size']} responses, {args['samples']} response(s) per prompt.
- Learning rate: {args['lr']}, warmup fraction {args['warmup']}, then {args.get('lr_schedule', 'cosine')}.
- Maximum prompt + response: {args['max_seq_len']} tokens.
- Maximum generated response: {args['max_new_tokens']} tokens.
- Prompts: `prompts-v8-jakosc50-train-16k.jsonl`.
- Code: https://github.com/adamo1139/poziomka-destylacja/tree/main/oprd_bridge

## Evaluation and limitations

Training representation loss decreased and representation cosine similarity
increased, but held-out sampled-token KL increased during this run. This release
does not establish an improvement in downstream task quality. Independent
benchmark and response-quality evaluation is still needed. The short response
limit also truncates a substantial fraction of generations.

Final metrics and training settings are in `training_summary.json`.
Loading this architecture requires the included custom modeling code
(`trust_remote_code=True`) and a compatible Transformers version; training used
Transformers 4.57.3. No new license is asserted here; the upstream model terms
continue to apply.
'''
    allowed = {'.json', '.jinja', '.py', '.safetensors', '.model', '.txt'}
    files = [p for p in sorted(checkpoint.iterdir()) if p.is_file()
             and not p.is_symlink() and (p.suffix in allowed or p.name == '.gitattributes')
             and not p.name.endswith('.index.json')]
    operations = [CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p)) for p in files]
    operations += [CommitOperationAdd(path_in_repo='README.md', path_or_fileobj=card.encode()),
                   CommitOperationAdd(path_in_repo='training_summary.json',
                                      path_or_fileobj=json.dumps(summary, indent=2).encode())]
    return operations, card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--public', action='store_true', help='Default: private repository.')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    operations, card = prepare(args.checkpoint, args.repo_id)
    if args.dry_run:
        print(card)
        print('Files:', ', '.join(op.path_in_repo for op in operations))
        return
    api = HfApi()
    api.whoami()  # Fail before creating a repository if credentials are missing.
    api.create_repo(args.repo_id, repo_type='model', private=not args.public, exist_ok=True)
    info = api.model_info(args.repo_id)
    if info.private != (not args.public):
        raise ValueError('Existing repository visibility differs from requested visibility')
    existing = set(api.list_repo_files(args.repo_id, repo_type='model'))
    if existing - {'.gitattributes'}:
        raise ValueError('Target repository is not empty; refusing to overwrite an existing model')
    result = api.create_commit(repo_id=args.repo_id, repo_type='model', operations=operations,
                               parent_commit=info.sha,
                               commit_message='Upload experimental OPRD-Bridge step 250 checkpoint')
    print(result.commit_url)
    remote = set(api.list_repo_files(args.repo_id, revision=result.oid))
    missing = {op.path_in_repo for op in operations} - remote
    if missing:
        raise RuntimeError(f'Missing uploaded files: {sorted(missing)}')
    print(f'Upload verified: https://huggingface.co/{args.repo_id}')


if __name__ == '__main__':
    main()
