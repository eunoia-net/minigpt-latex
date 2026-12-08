// Incremental CPU inference. Cache each layer's keys and values by position.
const floats = new Float32Array(Uint8Array.from(atob(packed), c => c.charCodeAt(0)).buffer);
const tensors = Object.fromEntries(Object.entries(spec).map(([name,[offset,shape]]) =>
  [name,floats.subarray(offset,offset+shape.reduce((a,b)=>a*b,1))]));
function linear(x,name) {
  const w=tensors[name+'.weight'], b=tensors[name+'.bias'];
  const y=new Float32Array(w.length/x.length);
  for(let i=0;i<y.length;i++){
    let s=b?.[i]||0, start=i*x.length;
    for(let j=0;j<x.length;j++) s+=w[start+j]*x[j];
    y[i]=s;
  }
  return y;
}
function norm(x,name) {
  const mean=x.reduce((a,b)=>a+b,0)/x.length;
  const scale=1/Math.sqrt(x.reduce((a,b)=>a+(b-mean)**2,0)/x.length+1e-5);
  return x.map((v,i)=>(v-mean)*scale*tensors[name+'.weight'][i]+tensors[name+'.bias'][i]);
}
function gelu(x) {
  const z=Math.abs(x)/Math.SQRT2,t=1/(1+.3275911*z);
  const tail=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-z*z);
  return x*.5*(1+Math.sign(x)*(1-tail));
}
function softmax(scores) {
  const m=Math.max(...scores), e=scores.map(v=>Math.exp(v-m)), sum=e.reduce((a,b)=>a+b,0);
  return e.map(v=>v/sum);
}
function predictToken(id,pos,cache,trace) {
  let x=tensors['tokens.weight'].slice(id*128,id*128+128);
  x=x.map((v,i)=>v+tensors['positions.weight'][pos*128+i]);
  for(let l=0;l<4;l++) {
    const name='blocks.'+l+'.', qkv=linear(norm(x,name+'attn_norm'),name+'qkv');
    cache[l].push(qkv);
    const joined=new Float32Array(128);
    for(let h=0;h<4;h++) {
      const offset=h*32;
      const att=softmax(cache[l].map(past=>{
        let dot=0;
        for(let j=0;j<32;j++) dot+=qkv[offset+j]*past[128+offset+j];
        return dot/Math.sqrt(32);
      }));
      for(let j=0;j<32;j++){
        let s=0;
        for(let k=0;k<att.length;k++) s+=att[k]*cache[l][k][256+offset+j];
        joined[offset+j]=s;
      }
      if(trace) {
        const head=trace[l][h];
        head.rows.push(att);
        head.values.push(Array.from(qkv.slice(256+offset,288+offset)));
        head.output=Array.from(joined.slice(offset,offset+32));
      }
    }
    const update=linear(joined,name+'out');
    x=x.map((v,i)=>v+update[i]);
    const ff=linear(linear(norm(x,name+'ff_norm'),name+'ff.0').map(gelu),name+'ff.2');
    x=x.map((v,i)=>v+ff[i]);
  }
  const logits=Array.from(linear(norm(x,'norm'),'readout'));
  logits[0]=logits[2]=-Infinity;
  return logits;
}
function completeFormula(prefix,sample=false) {
  const chars=Array.from(prefix);
  if(chars.length>63) throw Error('Use at most 63 prefix characters.');
  const ids=[0,...chars.map(c=>{
    const id=vocabulary.indexOf(c);
    if(id<3) throw Error('Character outside the training alphabet: '+JSON.stringify(c));
    return id;
  })];
  const cache=Array.from({length:4},()=>[]);
  const heads=cache.map(()=>Array.from({length:4},()=>({rows:[],values:[]})));
  let logits;
  ids.forEach((id,pos)=>{logits=predictToken(id,pos,cache,heads)});
  const probs=softmax(logits);
  let raw=prefix, eos=false;
  for(let pos=ids.length;pos<=64;pos++){
    let next=logits.indexOf(Math.max(...logits));
    if(sample) {
      let r=Math.random();
      next=softmax(logits.map(v=>v/.65)).findIndex(p=>(r-=p)<0);
      if(next<0) next=logits.indexOf(Math.max(...logits));
    }
    if(next===1){eos=true;break}
    raw+=vocabulary[next];
    if(pos<64) logits=predictToken(next,pos,cache,null);
  }
  return {raw,eos,heads,probs,prefix};
}
