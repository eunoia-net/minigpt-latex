import argparse
import json
import time
import torch
from torch.nn import functional as F
from model import GPT, ROOT, PAD, tensorize, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    train_lines = (ROOT/'data/train.txt').read_text().splitlines()
    vocab = ['<BOS>', '<EOS>', '<PAD>'] + sorted(set(''.join(train_lines)))
    model = GPT(vocab)
    train = tensorize(model, train_lines)
    val = tensorize(model, (ROOT/'data/validation.txt').read_text().splitlines())
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    best = float('inf')
    log = []
    start = time.perf_counter()
    for step in range(1,args.steps+1):
        batch = train[torch.randint(len(train),(16,))]
        lr = .001 * min(1,step/40) * (1 - .8*step/args.steps)
        opt.param_groups[0]['lr'] = lr
        logits, _ = model(batch[:,:-1])
        loss = F.cross_entropy(logits.flatten(0,1),batch[:,1:].flatten(),ignore_index=PAD)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%100 == 0 or step == args.steps:
            model.eval()
            val_loss, acc = score(model,val)
            log.append(dict(step=step,validation_loss=val_loss,validation_accuracy=acc))
            if val_loss < best:
                best = val_loss
                torch.save({'vocab':vocab,'weights':model.state_dict(),'step':step},ROOT/'checkpoint.pt')
            print(f'{step}: validation {val_loss:.3f}, {acc:.1%}, elapsed {time.perf_counter()-start:.0f}s',flush=True)
            (ROOT/'training.json').write_text(json.dumps(log,indent=2))
            model.train()


if __name__=='__main__':
    main()
