import sys,json,numpy as np

model,path,mode,out=sys.argv[1:]
assert mode in ('sft','dpo','ep')
if model=='cpu':
    W=np.zeros((257,257))
    enc=lambda s:list(s.encode())
    eos=256
    def score(item):
        ids,w=item
        x,y=np.array(ids[-len(w)-1:-1]),ids[-len(w):]
        l=W[x]-np.logaddexp.reduce(W[x],axis=1,keepdims=True)
        p=np.exp(l)
        i=np.arange(len(w))
        value=l[i,y]@w
        p[i,y]-=1
        def back(g):
            np.add.at(W,x,.1*g*p*np.array(w)[:,None])
        return value,back
    def save(name): np.save(name,W)
    def step(): pass
else:
    import torch as t
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    t.manual_seed(42)
    tok=AutoTokenizer.from_pretrained(model)
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    eos=tok.eos_token_id
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=t.bfloat16)
    m=AutoModelForCausalLM.from_pretrained(model,quantization_config=q,device_map={'':0})
    m.config.use_cache=False
    m=get_peft_model(prepare_model_for_kbit_training(m),LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,target_modules='all-linear'))
    m.train()
    opt=t.optim.AdamW(m.parameters(),lr=2e-5)
    def score(item):
        ids,w=item
        z=t.tensor(ids,device=m.device)
        a=m(z[None,:-1]).logits[0,-len(w):].float()
        v=-t.nn.functional.cross_entropy(a,z[-len(w):],reduction='none')@a.new_tensor(w)
        return v.item(),lambda g:(v*g).backward()
    def step():
        opt.step()
        opt.zero_grad()
    save=m.save_pretrained

def sample(x,parts,errors=None):
    ids=enc(x)
    w=[]
    for i,s in enumerate(parts):
        last=i==len(parts)-1
        a=enc('\n'+s)+[eos]*last
        ids+=a
        k=1.
        if errors is None and len(parts)>1:
            k=.4 if last else .6
        if errors and mode=='ep' and not last:
            k+=min(1,sum([1,.9,.8,.7,.5][int(c)] for c in sorted(set(errors[i]))))
        w+=[k]*len(a)
    return ids,w

pairs=[]
for line in open(path,encoding='utf8'):
    x,y,bad,e=json.loads(line)
    assert x and y and (not bad or (y!=bad and len(e)==len(bad)-1))
    loss,back=score(sample(x,y))
    back(-1)
    step()
    print('sft',-loss)
    if bad:
        pairs.append((sample(x,y,[]),sample(x,bad,e)))
save(out+'-sft')
if mode!='sft':
    assert pairs
    from contextlib import nullcontext
    with nullcontext() if model=='cpu' else t.no_grad():
        ref=[score(a)[0]-score(b)[0] for a,b in pairs]
    # Gradient of softplus(-beta * (policy gap - frozen SFT gap))
    for (a,b),r in zip(pairs,ref):
        u,f=score(a)
        v,g=score(b)
        d=.1*(u-v-r)
        k=float(.1*np.exp(-np.logaddexp(0,d)))
        f(-k)
        g(k)
        step()
        print(mode,np.logaddexp(0,-d))
    save(out)
