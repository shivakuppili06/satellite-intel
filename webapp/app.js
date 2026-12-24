const $ = id => document.getElementById(id)
const icons = {
 map:'M3 5l6-2 6 2 6-2v16l-6 2-6-2-6 2zM9 3v16M15 5v16',
 grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 upload:'M12 16V3m-6 6 6-6 6 6M4 15v5h16v-5',
 download:'M12 3v13m-6-6 6 6 6-6M4 16v5h16v-5',
 split:'M12 2v20M8 5H3v14h5M16 5h5v14h-5',
 expand:'M8 3H3v5m13-5h5v5M3 16v5h5m8 0h5v-5',
 info:'M12 11v5m0-9v.5M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0'
}
document.querySelectorAll('[data-icon]').forEach(el=>{
 el.insertAdjacentHTML('afterbegin','<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[el.dataset.icon]+'"/></svg>')
})
let data, current, zoom=1, view='split'
const url = (key,scene=current) => '/api/scenes/'+scene.id+'/'+key+
 (scene.variant&&['mask','cloud','labels'].includes(key)?'?model='+scene.modelId:'')
let requestId=0
async function selectModel(scene){
 const token=++requestId, model=$('model').value
 $('modelBox').hidden=!!scene.greenPixels
 $('classification').textContent=''
 $('scores').textContent='Loading model…'
 $('layer').removeAttribute('src')
 $('bar').replaceChildren()
 $('legend').replaceChildren()
 $('foot').textContent=$('count').textContent=''
 $('mode').disabled=$('export').disabled=true
 let result=scene
 if(!scene.greenPixels && (scene.modelId!==model || scene.confidence==null)){
  try{
   const res=await fetch(url('prediction',scene)+'?model='+model)
   if(!res.ok)throw Error('Could not load this checkpoint. Try another model.')
   const {classification,cloud,cloudConfidence,...base}=scene
   result={...base,...await res.json(),variant:true}
  }catch(e){if(token===requestId)$('scores').textContent=e.message;return}
 }
 if(token!==requestId)return
 current=result
 const s=data.scores[model], mode=$('mode')
 $('scores').textContent=s?.benin!=null?'Seed 42 mIoU · Benin validation '+pct(s.benin)+'\nSouth Africa test '+pct(s.sa)+' · BN '+(s.bn==null?'pending':pct(s.bn)):'Study scores pending'
 if(model==='seg_only')$('scores').textContent+='\nFP32 transfer after instability. Other standard probes used mixed precision.'
 if(model==='multitask')$('scores').textContent+='\nRecalibrated transfer used FP32 after instability.'
 if(result.classification){
  const top=result.classification.map((p,i)=>({p,i})).sort((a,b)=>b.p-a.p).slice(0,3)
  $('classification').textContent='Top land-cover scores'
  for(const {p,i} of top){
   const line=document.createElement('div'), meter=document.createElement('meter')
   line.textContent=data.classNames[i]+' · '+pct(p)
   meter.value=p
   meter.setAttribute('aria-label',data.classNames[i])
   $('classification').append(line,meter)
  }
 }
 mode.options[2].disabled=mode.options[2].hidden=!result.cloud
 if(mode.value==='cloud'&&!result.cloud)mode.value='mask'
 mode.disabled=!!scene.greenPixels
 $('export').disabled=false
 draw();display()
}
$('model').onchange=()=>selectModel(data.scenes.find(s=>s.id===current.id))
const pct = n => (n*100).toFixed(1)+'%'
function tiles(container, scenes){
 $(container).replaceChildren()
 for(const scene of scenes){
  const el=document.createElement('button')
  el.className='tile'
  el.innerHTML='<img loading="lazy" alt=""><span></span><small></small>'
  el.querySelector('img').src=url('rgb',scene)
  el.querySelector('span').textContent=scene.name
  el.querySelector('small').textContent=scene.greenPixels ? 'RGB  ·  '+scene.width+' × '+scene.height : scene.date ? 'Sentinel-2  ·  '+scene.date : 'Uploaded  ·  256 × 256'
  el.onclick=()=>{location.hash='explore/'+scene.id}
  $(container).append(el)
 }
 if(!scenes.length) $(container).textContent='No matching scenes.'
}
function draw(){
 if(!current)return
 const rgb=current.greenPixels, veg=$('mode').value==='ndvi', cloud=$('mode').value==='cloud'
 const key=rgb?'greenPixels':veg?'vegetation':cloud?'cloud':'classes'
 const labels=rgb?['Other colors','Green dominant']:veg?['Below 0.2','0.2 – 0.4','0.4 – 0.6','0.6 – 0.8','0.8 and above']:data[key].map((_,i)=>'Class '+i)
 const total=rgb?current.width*current.height:veg?current.valid:65536
 $('count').textContent=total.toLocaleString()+' px'
 $('layer').src=url($('mode').value)
 document.querySelector('.right').textContent=rgb?'Green pixels':veg?'NDVI':cloud?'Cloud mask':'Segmentation'
 $('bar').replaceChildren()
 $('legend').replaceChildren()
 current[key].forEach((n,i)=>{
  const seg=document.createElement('i')
  seg.style.background=data[key][i]
  seg.style.width=(100*n/total)+'%'
  seg.title=labels[i]+' · '+pct(n/total)
  $('bar').append(seg)
  const row=document.createElement('div')
  row.className='row'
  row.innerHTML='<span class="dot"></span><span></span><strong></strong>'
  row.firstChild.style.background=data[key][i]
  row.children[1].textContent=labels[i]
  row.lastChild.textContent=pct(n/total)
  row.title=n.toLocaleString()+' pixels'
  $('legend').append(row)
 })
 $('foot').textContent=rgb?'Visible color only. NDVI and model predictions require a four-band TIFF.':veg?'Mean NDVI   '+current.mean.toFixed(3)+'  ·  Valid pixels only':current.model+'  ·  7 predicted classes'
 if(cloud)$('foot').textContent='CloudSEN12+ val was used in training. Held-out accuracy is unknown.'
 if(!rgb&&!veg){
  const value=cloud?current.cloudConfidence:current.confidence
  const meter=document.createElement('meter')
  meter.value=value
  meter.setAttribute('aria-label','Mean winning pixel score')
  $('foot').append(meter,'Mean pixel confidence '+pct(value)+'. Model scores can overstate accuracy.')
 }
}
function display(){
 const split=view==='split'
 $('slider').hidden=$('divider').hidden=!split
 document.querySelector('.right').hidden=view==='rgb'
 document.querySelector('.left').hidden=view==='overlay'
 $('layer').hidden=view==='rgb'
 $('alpha').disabled=view==='rgb'
 $('layer').style.opacity=$('alpha').value/100
 $('percent').textContent=$('alpha').value+'%'
 const pos=Number($('slider').value)
 $('canvas').style.setProperty('--pos',pos+'%')
 $('canvas').style.setProperty('--split',(split?50+(pos-50)/zoom:0)+'%')
 $('canvas').style.setProperty('--zoom',zoom)
 $('reset').textContent=zoom+'×'
 document.querySelectorAll('[data-view]').forEach(btn=>{
  btn.classList.toggle('active',btn.dataset.view===view)
  btn.setAttribute('aria-pressed',btn.dataset.view===view)
 })
}
function route(){
 if(!data)return
 const [page,id]=location.hash.slice(1).split('/')
 const lib=page==='library'
 $('library').hidden=!lib
 $('explore').hidden=lib||!data.scenes.length
 document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash===(lib?'#library':'#explore')))
 if(lib){$('search').value='';tiles('all',data.scenes)}
 else if(data.scenes.length){
  current=data.scenes.find(s=>s.id===id)||current||data.scenes[0]
  $('title').textContent=current.name
  $('region').textContent=current.date?'GEO-BENCH   /   WEST AFRICA':'LOCAL UPLOAD'
  const rgb=!!current.greenPixels, mode=$('mode')
  if(rgb)mode.value='mask'
  mode.options[0].textContent=rgb?'Green pixels (RGB)':'Land cover segmentation'
  mode.options[1].hidden=mode.options[1].disabled=mode.disabled=rgb
  $('meta').textContent=rgb?current.width+' × '+current.height+' px · RGB preview':(current.date?'Sentinel-2   ·   '+current.date+'   ·   ':'')+'256 × 256 px   ·   4 bands'
  $('base').alt=rgb?'Uploaded image':'Contrast-stretched satellite tile'
  if(rgb&&!$('scene').classList.contains('fit'))$('fit').click()
  $('base').src=url('rgb')
  zoom=1
  $('slider').value=50
  selectModel(data.scenes.find(s=>s.id===current.id))
  tiles('recent',data.scenes.filter(s=>s.id!==current.id).slice(0,4))
 }
 window.scrollTo(0,0)
}
async function load(){
 const res=await fetch('/api/scenes')
 if(!res.ok)throw Error('Could not load the scene library.')
 data=await res.json()
 $('notice').textContent=data.scenes.length?'':'Upload a JPG, PNG or four-band TIFF to start.'
 route()
}
function dialog(title,html){
 $('dialogTitle').textContent=title
 $('content').innerHTML=html
 $('modal').showModal()
}
$('close').onclick=()=>$('modal').close()
$('about').onclick=()=>current?.greenPixels ? dialog('Green pixels','<p>The overlay highlights pixels where green exceeds both red and blue by at least 10 on a 0?255 scale. Green labels and graphics also count.</p><p>Percentages cover the full preview, resized to at most 2048 pixels per side. Export the original for full resolution.</p>') : dialog('About this analysis','<p>The ResNet-50 model predicts seven land cover classes from Sentinel-2 imagery in Benin. The dataset supplies numeric IDs only. Predictions for other locations may be unreliable.</p><p>NDVI measures vegetation using (near-infrared − red) / (near-infrared + red). Black pixels with no signal are excluded from NDVI statistics.</p><p>The preview uses contrast stretching and crops to fit. Percentages and exports cover the full tile.</p>')
$('export').onclick=()=>{
 dialog('Export scene','<p>Download the full tile or its analysis.</p>')
 const files=current.greenPixels?[['source','Original image',current.mime==='image/jpeg'?'jpg':'png'],['mask','Green pixel overlay','png']]:[['source','Four-band source','tif'],['rgb','Original preview','png'],['mask','Color segmentation','png'],['labels','Class IDs (0–6)','png'],['ndvi','NDVI visualization','png']]
 if(current.cloud)files.push(['cloud','Cloud mask','png'])
 for(const [key,name,ext] of [...files,['json','Analysis summary','json']]){
  const a=document.createElement('a')
  a.className='download'
  a.textContent=name+' · '+ext.toUpperCase()
  a.download=current.id.slice(0,8)+'-'+key+'.'+ext
  a.href=key==='json'?URL.createObjectURL(new Blob([JSON.stringify(current,null,2)],{type:'application/json'})):url(key)
  if(key==='json')$('modal').addEventListener('close',()=>URL.revokeObjectURL(a.href),{once:true})
  $('content').append(a)
 }
}
$('upload').onclick=()=>{
 dialog('Upload an image','<p><b>JPG or PNG</b> · Photos and map screenshots up to 12 MiB and 24 megapixels. See green pixels by color. Crop out menus and labels for better results.</p><p><b>Four-band TIFF</b> · For segmentation and NDVI, use an uncompressed 256 × 256 tile up to 2 MiB with B2, B3, B4, B8 reflectance scaled to 1 or 10,000.</p><input id="file" type="file" accept=".tif,.tiff,.jpg,.jpeg,.png" aria-label="Choose image"><p>Images and results stay in your local library.</p><div id="message" role="status"></div><button class="primary" id="run">Analyze image</button>')
 $('run').onclick=async()=>{
  const file=$('file').files[0], msg=$('message'), btn=$('run')
  const mime=({jpg:'image/jpeg',jpeg:'image/jpeg',png:'image/png',tif:'image/tiff',tiff:'image/tiff'})[file?.name.split('.').pop().toLowerCase()]
  if(!mime){msg.textContent='Choose a JPG, PNG or TIFF.';return}
  if(file.size>(mime==='image/tiff'?2:12)*1048576){msg.textContent='Maximum size is 2 MiB for TIFF or 12 MiB for JPG/PNG.';return}
  btn.disabled=true
  btn.textContent='Analyzing…'
  try{
   const res=await fetch('/api/scenes',{method:'POST',headers:{'Content-Type':mime,'X-Name':encodeURIComponent(file.name)},body:file})
   const result=await res.json()
   if(!res.ok)throw Error(result.error)
   await load()
   if(btn.isConnected)$('modal').close()
   location.hash='explore/'+result.id
  }catch(e){msg.textContent=e.message}
  finally{btn.disabled=false;btn.textContent='Analyze image'}
 }
}
$('search').oninput=e=>tiles('all',data.scenes.filter(s=>s.name.toLowerCase().includes(e.target.value.trim().toLowerCase())))
$('mode').onchange=()=>{if(view==='rgb')view='split';draw();display()}
$('slider').oninput=$('alpha').oninput=display
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{view=b.dataset.view;display()})
$('plus').onclick=()=>{zoom=Math.min(4,zoom+.5);display()}
$('minus').onclick=()=>{zoom=Math.max(1,zoom-.5);display()}
$('reset').onclick=()=>{zoom=1;display()}
$('fit').onclick=()=>{
 const fit=$('scene').classList.toggle('fit')
 $('fit').textContent=fit?'Fill view':'Fit tile'
 $('fit').setAttribute('aria-pressed',fit)
 zoom=1
 display()
}
$('expand').onclick=()=>document.querySelector('.viewer').classList.toggle('expanded')
window.addEventListener('keydown',e=>{if(e.key==='Escape')document.querySelector('.viewer').classList.remove('expanded')})
window.addEventListener('hashchange',route)
load().catch(e=>$('notice').textContent=e.message)
