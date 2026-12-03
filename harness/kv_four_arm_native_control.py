"""Check if ordinary greedy generation under the checkpoint template yields complete tool actions."""
import gzip
import json
import os
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from kv_cumulative_prefix import forward
from kv_executor import load_hf
from kv_four_arm_quality import tool_action,identity

@torch.inference_mode()
def main():
    with gzip.open("prompts.json.gz","rt") as f:
        pkt=json.load(f)
    model,tok=load_hf("model","cuda","bfloat16")
    eos={tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")}
    rows=[]
    for e in pkt["rows"]:
        lg,cache=forward(model,e["tokens"])
        seen=[]
        action=None
        end="cap"
        with sdpa_kernel(SDPBackend.MATH):
            for j in range(256):
                new=int(lg.argmax())
                seen.append(new)
                if new in eos:
                    end="eos"
                    break
                text=tok.decode(seen,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                action=tool_action(text)
                if action is not None:
                    end="action"
                    break
                if j<255:
                    lg,cache=forward(model,[new],cache)
        rows.append(dict(issue=e["issue"],variant=e["variant"],stop=end,tokens=len(seen),ids=seen,
                         action=action,action_hash=identity(action) if action else None))
        print(e["issue"],e["variant"],end,len(seen),flush=True)
        del cache,lg
    Path("native-control.json").write_text(json.dumps(dict(job=os.environ["SLURM_JOB_ID"],gpu=torch.cuda.get_device_name(),
         design=pkt["design"],rows=rows),allow_nan=False))

if __name__=="__main__":
    main()
