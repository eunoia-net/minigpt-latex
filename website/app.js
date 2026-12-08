const el=id=>document.getElementById(id);
const token=c=>c===' '?'␣':c;
const element=(tag,txt)=>Object.assign(document.createElement(tag),{textContent:txt});
let current;
for(const control of ['layer','head']){
  for(let i=1;i<=4;i++) el(control).add(new Option(i,i-1));
  el(control).onchange=inspect;
}
function inspect(){
  const head=current.heads[+el('layer').value][+el('head').value];
  const labels=['BOS',...Array.from(current.prefix,token)], table=document.createElement('table');
  table.setAttribute('aria-label','Causal attention weights');
  const header=table.insertRow();
  for(const name of ['',...labels]) header.append(element('th',name));
  head.rows.forEach((weights,i)=>{
    const tr=table.insertRow();
    tr.append(element('th',labels[i]));
    labels.forEach((name,j)=>{
      const td=tr.insertCell(), w=weights[j]||0;
      td.style.background=j>i?'#f0f2f4':`hsl(199 47% ${94-65*w}%)`;
      td.title=`Query ${i}, key ${j}: ${w.toFixed(5)}`;
      td.setAttribute('aria-label',td.title);
    });
  });
  el('grid').replaceChildren(table);
  const last=head.rows.at(-1);
  el('weights').textContent=last.map((w,i)=>labels[i]+' ['+i+'] '+w.toFixed(4)).join(' · ');
  const sums=head.values.reduce((acc,v,i)=>acc.map((a,j)=>a+last[i]*v[j]),Array(32).fill(0));
  const difference=Math.max(...sums.map((s,i)=>Math.abs(s-head.output[i])));
  el('verify').textContent='Each row is softmax(QKᵀ / √32) over visible positions. Summing the value vectors using the final row’s weights matches the recorded head output with a maximum absolute difference of '+difference.toExponential(2)+' across 32 components.';
}
function run(sample){
  try{current=completeFormula(el('prefix').value,sample)}catch(e){el('error').textContent=e.message;return}
  el('error').textContent='';
  const {prefix,raw,eos,probs}=current;
  el('raw').replaceChildren(document.createTextNode(prefix),element('mark',raw.slice(prefix.length)));
  el('stop').textContent=(eos?'End marker reached':'Context limit reached')+' · '+(sample?'Sampled · Temperature 0.65':'Greedy decoding');
  try{
    if(!raw.trim()) throw Error('The completion is empty.');
    const markup=katex.renderToString(raw,{output:'mathml',displayMode:true,throwOnError:true,trust:false});
    el('math').innerHTML=markup;
  }catch(e){
    const msg=element('span','Rendering failed. '+e.message);
    msg.className='parse';el('math').replaceChildren(msg);
  }
  el('probs').replaceChildren();
  probs.map((p,i)=>({p,i})).sort((a,b)=>b.p-a.p).slice(0,5).forEach(({p,i})=>{
    const row=element('div',''),track=element('div',''),fill=element('div','');
    row.className='prob';track.className='track';fill.className='fill';fill.style.width=p*100+'%';
    track.append(fill);row.append(element('code',token(vocabulary[i])),track,element('span',(p*100).toFixed(1)+'%'));el('probs').append(row);
  });
  el('first').textContent='First generated token: '+token(raw.slice(prefix.length)[0]||'EOS');
  inspect();
}
el('form').onsubmit=e=>{e.preventDefault();run(false)};
el('sample').onclick=()=>run(true);
document.querySelectorAll('.examples button').forEach(b=>b.onclick=()=>{el('prefix').value=b.textContent;run(false)});
run(false);
