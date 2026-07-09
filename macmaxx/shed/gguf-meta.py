#!/usr/bin/env python3
"""kingship/gguf-meta — probe a GGUF's REAL architecture from its own bytes.

Never assume a model's shape from its name or a memory. This reads the actual
metadata + tensor names: arch, layers, MoE expert counts, MLA dims, vocab, AND
whether a native MTP/nextn speculator head survived the quant.

Usage:
  gguf-meta.py MODEL.gguf              # metadata + MoE/MLA summary of one shard
  gguf-meta.py --tensors MODEL.gguf    # also scan tensor names (MTP/nextn detection)
  gguf-meta.py --tensors *.gguf        # scan every shard (MTP head lives in the LAST one)

Load-bearing lesson baked in: the MTP head is the highest-index block and lives
in the final shard. Scanning only shard 1 (metadata-only) or shard 2 will report
"no MTP" falsely. Pass every shard when hunting for it.
"""
import sys, struct, re, glob

def _read_meta(path, want_tensors):
    f = open(path, 'rb')
    if f.read(4) != b'GGUF':
        return {"_error": "not a GGUF file"}
    struct.unpack('<I', f.read(4))  # version
    n_t = struct.unpack('<Q', f.read(8))[0]
    n_kv = struct.unpack('<Q', f.read(8))[0]

    def rs():
        n = struct.unpack('<Q', f.read(8))[0]
        return f.read(n).decode('utf-8', 'replace')

    def rv(t):
        if t == 0:  return struct.unpack('<b', f.read(1))[0]
        if t == 1:  return struct.unpack('<B', f.read(1))[0]
        if t == 2:  return struct.unpack('<h', f.read(2))[0]
        if t == 3:  return struct.unpack('<H', f.read(2))[0]
        if t == 4:  return struct.unpack('<i', f.read(4))[0]
        if t == 5:  return struct.unpack('<I', f.read(4))[0]
        if t == 6:  return struct.unpack('<f', f.read(4))[0]
        if t == 7:  return struct.unpack('<?', f.read(1))[0]
        if t == 8:  return rs()
        if t == 9:
            et = struct.unpack('<I', f.read(4))[0]
            ln = struct.unpack('<Q', f.read(8))[0]
            return [rv(et) for _ in range(ln)]
        if t == 10: return struct.unpack('<q', f.read(8))[0]
        if t == 11: return struct.unpack('<Q', f.read(8))[0]
        if t == 12: return struct.unpack('<d', f.read(8))[0]
        raise ValueError(f"unknown gguf type {t}")

    meta, tok_count = {}, None
    for _ in range(n_kv):
        k = rs()
        t = struct.unpack('<I', f.read(4))[0]
        # token list can be enormous — count it, don't materialize the strings twice
        if k == 'tokenizer.ggml.tokens' and t == 9:
            et = struct.unpack('<I', f.read(4))[0]
            ln = struct.unpack('<Q', f.read(8))[0]
            tok_count = ln
            for _ in range(ln):
                rv(et)
            continue
        v = rv(t)
        meta[k] = v
    if tok_count is not None:
        meta['tokenizer.ggml.tokens_count'] = tok_count

    names = []
    if want_tensors:
        for _ in range(n_t):
            nm = rs()
            nd = struct.unpack('<I', f.read(4))[0]
            for _ in range(nd):
                struct.unpack('<Q', f.read(8))
            struct.unpack('<I', f.read(4))  # ggml type
            struct.unpack('<Q', f.read(8))  # offset
            names.append(nm)
    meta['_n_tensors'] = n_t
    meta['_tensor_names'] = names
    return meta

def _summ(path, meta):
    arch = meta.get('general.architecture', '?')
    def g(suffix, default=None):
        return meta.get(f'{arch}.{suffix}', default)
    print(f"\n== {path}")
    print(f"  arch={arch}  name={meta.get('general.name','?')}  tensors={meta.get('_n_tensors')}")
    print(f"  layers={g('block_count')}  dense_lead={g('leading_dense_block_count')}  "
          f"embed={g('embedding_length')}  vocab={g('vocab_size')} / tok_count={meta.get('tokenizer.ggml.tokens_count')}")
    print(f"  tokenizer={meta.get('tokenizer.ggml.model')} pre={meta.get('tokenizer.ggml.pre')}")
    if g('expert_count'):
        print(f"  MoE: experts={g('expert_count')} used={g('expert_used_count')} "
              f"shared={g('expert_shared_count')} expert_ffn={g('expert_feed_forward_length')}")
    if g('attention.kv_lora_rank'):
        print(f"  MLA: kv_lora={g('attention.kv_lora_rank')} q_lora={g('attention.q_lora_rank')} "
              f"key_len={g('attention.key_length')} mla_key={g('attention.key_length_mla')}")
    names = meta.get('_tensor_names', [])
    if names:
        mtp = [n for n in names if any(k in n.lower()
               for k in ('nextn', 'mtp', 'eh_proj', 'shared_head', 'enorm', 'hnorm'))]
        blks = sorted({int(m.group(1)) for n in names if (m := re.match(r'blk\.(\d+)\.', n))})
        span = f"{blks[0]}..{blks[-1]}" if blks else "none"
        print(f"  blocks in shard: {span}")
        print(f"  >> MTP/nextn speculator head: {'PRESENT ' + str(mtp[:6]) if mtp else 'not in this shard'}")

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--tensors']
    want = '--tensors' in sys.argv[1:]
    files = []
    for a in args:
        files.extend(sorted(glob.glob(a)) if any(c in a for c in '*?[') else [a])
    if not files:
        print(__doc__)
        sys.exit(1)
    for p in files:
        try:
            _summ(p, _read_meta(p, want))
        except Exception as e:
            print(f"\n== {p}\n  ERROR: {e}")
