// iPhone-style enhancer (image + video) with export
// Uses canvas pixel processing (YCbCr skin mask + separable gaussian blur + tone/vibrance/warmth + unsharp mask)

const fileInput = document.getElementById('fileInput');
const enhanceBtn = document.getElementById('enhanceBtn');
const undoBtn = document.getElementById('undoBtn');
const downloadImageBtn = document.getElementById('downloadImageBtn');
const exportVideoBtn = document.getElementById('exportVideoBtn');
const beforeDiv = document.getElementById('before');
const afterDiv = document.getElementById('after');
const compareSlider = document.getElementById('compareSlider');
const progress = document.getElementById('progress');
const progressText = document.getElementById('progressText');

const warmthInput = document.getElementById('warmth');
const vibranceInput = document.getElementById('vibrance');
const skinAmtInput = document.getElementById('skinAmt');
const skinRadInput = document.getElementById('skinRad');
const sharpenInput = document.getElementById('sharpen');

const warmthVal = document.getElementById('warmthVal');
const vibranceVal = document.getElementById('vibranceVal');
const skinAmtVal = document.getElementById('skinAmtVal');
const skinRadVal = document.getElementById('skinRadVal');
const sharpenVal = document.getElementById('sharpenVal');

warmthVal.textContent = warmthInput.value;
vibranceVal.textContent = vibranceInput.value;
skinAmtVal.textContent = skinAmtInput.value;
skinRadVal.textContent = skinRadInput.value;
sharpenVal.textContent = sharpenInput.value;

[warmthInput, vibranceInput, skinAmtInput, skinRadInput, sharpenInput].forEach(inp=>{
  inp.addEventListener('input', ()=>{
    document.getElementById(inp.id + 'Val').textContent = inp.value;
  });
});

let mediaURL = null;
let isVideo = false;
let videoEl = null;
let beforeCanvas = null;
let afterCanvas = null;
let beforeCtx = null;
let afterCtx = null;
let processingLoop = false;
let recorder = null;
let recordedChunks = [];
let lastProcessedDataURL = null;

// ---- helpers ----
function clamp(v){ return v<0?0:(v>255?255:Math.round(v)); }
function rgb2ycbcr(r,g,b){ const Y=0.299*r+0.587*g+0.114*b; const Cb=128 - 0.168736*r - 0.331264*g + 0.5*b; const Cr=128 + 0.5*r - 0.418688*g - 0.081312*b; return {Y,Cb,Cr}; }

// gaussian kernel and separable blur
function gaussianKernel1D(radius){ const sigma=Math.max(0.1, radius/2); const size=radius*2+1; const k=new Float32Array(size); const c=1/(Math.sqrt(2*Math.PI)*sigma); const den=2*sigma*sigma; let s=0; for(let i=0;i<size;i++){ const x=i-radius; const v=c*Math.exp(-x*x/den); k[i]=v; s+=v;} for(let i=0;i<size;i++) k[i]/=s; return k; }

function blurSeparable(src, w, h, radius){
  if(radius<=0) return new Uint8ClampedArray(src);
  const k = gaussianKernel1D(radius);
  const tmp = new Float32Array(w*h*4);
  const out = new Uint8ClampedArray(w*h*4);
  // horiz
  for(let y=0;y<h;y++){
    for(let x=0;x<w;x++){
      let r=0,g=0,b=0,a=0;
      for(let i=-radius;i<=radius;i++){
        const xx=Math.min(w-1, Math.max(0, x+i));
        const off=(y*w+xx)*4; const kv=k[i+radius];
        r+=src[off]*kv; g+=src[off+1]*kv; b+=src[off+2]*kv; a+=src[off+3]*kv;
      }
      const o=(y*w+x)*4; tmp[o]=r; tmp[o+1]=g; tmp[o+2]=b; tmp[o+3]=a;
    }
  }
  // vert
  for(let y=0;y<h;y++){
    for(let x=0;x<w;x++){
      let r=0,g=0,b=0,a=0;
      for(let i=-radius;i<=radius;i++){
        const yy=Math.min(h-1, Math.max(0, y+i));
        const off=(yy*w+x)*4; const kv=k[i+radius];
        r+=tmp[off]*kv; g+=tmp[off+1]*kv; b+=tmp[off+2]*kv; a+=tmp[off+3]*kv;
      }
      const o=(y*w+x)*4; out[o]=Math.round(r); out[o+1]=Math.round(g); out[o+2]=Math.round(b); out[o+3]=Math.round(a);
    }
  }
  return out;
}

function unsharpMask(base, w, h, radius, amount){
  if(amount<=0) return base;
  const blurred = blurSeparable(base, w, h, radius);
  for(let i=0;i<base.length;i+=4){
    base[i]   = clamp(base[i]   + (base[i]   - blurred[i])   * amount);
    base[i+1] = clamp(base[i+1] + (base[i+1] - blurred[i+1]) * amount);
    base[i+2] = clamp(base[i+2] + (base[i+2] - blurred[i+2]) * amount);
  }
  return base;
}

// main HQ pipeline
function processImageDataHQ(srcImgData, opts={}){
  const w=srcImgData.width, h=srcImgData.height;
  const src=srcImgData.data;
  const skinRadius = Number(opts.skinRadius ?? 6);
  const skinStrength = Number(opts.skinStrength ?? 0.34);
  const exposure = Number(opts.exposure ?? 0.06);
  const contrast = Number(opts.contrast ?? 1.14);
  const vibrance = Number(opts.vibrance ?? 0.22);
  const warmth = Number(opts.warmth ?? 8);
  const sharpen = Number(opts.sharpen ?? 0.28);

  const blurred = blurSeparable(src, w, h, skinRadius);
  const out = new Uint8ClampedArray(w*h*4);

  for(let i=0;i<out.length;i+=4){
    const r=src[i], g=src[i+1], b=src[i+2];
    const rB=blurred[i], gB=blurred[i+1], bB=blurred[i+2];

    const {Y,Cb,Cr} = rgb2ycbcr(r,g,b);
    const cbC=102, crC=153, cbW=35, crW=30;
    const dCb = Math.max(0, Math.abs(Cb-cbC)-cbW);
    const dCr = Math.max(0, Math.abs(Cr-crC)-crW);
    let mask = 1 - Math.min(1, Math.sqrt(dCb*dCb + dCr*dCr)/40);
    const yN = Y/255; mask *= Math.max(0, Math.min(1, (yN-0.12)/(0.88-0.12)));
    mask *= skinStrength * (Number(opts.skinAmtFactor ?? 1));

    const Rs = r*(1-mask) + rB*mask;
    const Gs = g*(1-mask) + gB*mask;
    const Bs = b*(1-mask) + bB*mask;

    let R = (Rs - 128)*contrast + 128 + exposure*50;
    let G = (Gs - 128)*contrast + 128 + exposure*50;
    let B = (Bs - 128)*contrast + 128 + exposure*50;

    const avg = (R+G+B)/3;
    const C = Math.hypot(R-avg, G-avg, B-avg);
    const vibK = 1 + vibrance * (1 - Math.exp(-C/40));
    R = avg + (R - avg)*vibK;
    G = avg + (G - avg)*vibK;
    B = avg + (B - avg)*vibK;

    R = R * (1 + warmth*0.002) + warmth*0.6;
    B = B * (1 - warmth*0.001) - warmth*0.6*0.1;

    out[i]=clamp(R); out[i+1]=clamp(G); out[i+2]=clamp(B); out[i+3]=255;
  }

  unsharpMask(out, w, h, Math.max(1, Math.round(skinRadius*0.6)), Number(opts.sharpenFactor ?? sharpen));
  return new ImageData(out, w, h);
}

// ---- UI & flow ----
fileInput.addEventListener('change', async (e)=>{
  resetState();
  const f = e.target.files[0];
  if(!f) return;
  if(mediaURL){ URL.revokeObjectURL(mediaURL); mediaURL=null; }
  mediaURL = URL.createObjectURL(f);
  isVideo = f.type.startsWith('video');

  if(!beforeCanvas){
    beforeCanvas = document.createElement('canvas');
    afterCanvas  = document.createElement('canvas');
    beforeCtx = beforeCanvas.getContext('2d', { willReadFrequently:true });
    afterCtx  = afterCanvas.getContext('2d', { willReadFrequently:true });
  }

  beforeDiv.innerHTML=''; afterDiv.innerHTML='';

  if(isVideo){
    videoEl = document.createElement('video');
    videoEl.src = mediaURL;
    videoEl.muted = true; videoEl.loop = true; videoEl.playsInline = true;
    videoEl.controls = true; // allow playback controls
    beforeDiv.appendChild(videoEl); // now video actually appears on screen

    await videoEl.play().catch(()=>{});
    await new Promise(r=> videoEl.onloadedmetadata = r);

    const w = videoEl.videoWidth, h = videoEl.videoHeight;
    beforeCanvas.width = afterCanvas.width = w;
    beforeCanvas.height = afterCanvas.height = h;

    beforeCtx.drawImage(videoEl,0,0,w,h);
    afterCtx.drawImage(videoEl,0,0,w,h);

    const afterVisual = document.createElement('img');
    afterVisual.src=afterCanvas.toDataURL();
    afterVisual.alt='enhanced';
    afterDiv.appendChild(afterVisual);

    enhanceBtn.disabled = false;
    exportVideoBtn.disabled = true;
  } else {
    const img = new Image();
    img.onload = ()=>{
      const w = img.naturalWidth, h = img.naturalHeight;
      beforeCanvas.width = afterCanvas.width = w;
      beforeCanvas.height = afterCanvas.height = h;
      beforeCtx.drawImage(img,0,0,w,h);
      afterCtx.drawImage(img,0,0,w,h);
      const beforeVisual = document.createElement('img'); beforeVisual.src = beforeCanvas.toDataURL(); beforeVisual.alt='original';
      const afterVisual = document.createElement('img'); afterVisual.src = afterCanvas.toDataURL(); afterVisual.alt='enhanced';
      beforeDiv.appendChild(beforeVisual); afterDiv.appendChild(afterVisual);
      enhanceBtn.disabled = false;
    };
    img.src = mediaURL;
  }

  afterDiv.style.width = compareSlider.value + '%';
  compareSlider.addEventListener('input', ()=> afterDiv.style.width = compareSlider.value + '%');
});

function resetState(){
  stopProcessingLoop();
  if(beforeDiv) beforeDiv.innerHTML=''; if(afterDiv) afterDiv.innerHTML='';
  lastProcessedDataURL = null;
  downloadImageBtn.disabled = true;
  exportVideoBtn.disabled = true;
  undoBtn.disabled = true;
  enhanceBtn.disabled = true;
}

// Enhancement button
enhanceBtn.addEventListener('click', async ()=>{
  if(!beforeCanvas) return;
  if(isVideo){
    startProcessingLoop();
    exportVideoBtn.disabled = false;
    undoBtn.disabled = false;
    downloadImageBtn.disabled = true;
  } else {
    showProgress('Processing image...');
    await new Promise(res=> setTimeout(res, 60));
    const src = beforeCtx.getImageData(0,0,beforeCanvas.width,beforeCanvas.height);
    const out = processImageDataHQ(src, {
      skinRadius: Number(skinRadInput.value),
      skinStrength: Number(skinAmtInput.value)/100,
      exposure: 0.06,
      contrast: 1.14,
      vibrance: Number(vibranceInput.value)/100,
      warmth: Number(warmthInput.value),
      sharpen: Number(sharpenInput.value)/100
    });
    afterCtx.putImageData(out, 0, 0);
    afterDiv.innerHTML='';
    const afterVisual = document.createElement('img'); afterVisual.src = afterCanvas.toDataURL('image/jpeg',0.95); afterDiv.appendChild(afterVisual);
    lastProcessedDataURL = afterVisual.src;
    hideProgress();
    downloadImageBtn.disabled = false;
    undoBtn.disabled = false;
  }
});

// processing loop for video
function startProcessingLoop(){
  if(!videoEl || !beforeCanvas) return;
  processingLoop = true;
  beforeDiv.innerHTML=''; afterDiv.innerHTML='';
  beforeDiv.appendChild(videoEl); // keep actual playing video on left
  const afterVis = document.createElement('img');
  afterDiv.appendChild(afterVis);

  const w = beforeCanvas.width, h = beforeCanvas.height;
  videoEl.play().catch(()=>{});

  function frame(){
    if(!processingLoop) return;
    beforeCtx.drawImage(videoEl, 0,0,w,h);
    const src = beforeCtx.getImageData(0,0,w,h);
    const out = processImageDataHQ(src, {
      skinRadius: Number(skinRadInput.value),
      skinStrength: Number(skinAmtInput.value)/100,
      exposure: 0.05,
      contrast: 1.12,
      vibrance: Number(vibranceInput.value)/100,
      warmth: Number(warmthInput.value),
      sharpen: Number(sharpenInput.value)/100
    });
    afterCtx.putImageData(out,0,0);
    afterVis.src  = afterCanvas.toDataURL('image/jpeg',0.6);
    requestAnimationFrame(frame);
  }
  frame();
}

function stopProcessingLoop(){
  processingLoop = false;
  if(videoEl){ try{ videoEl.pause(); videoEl.currentTime = 0; } catch(e){} }
}

downloadImageBtn.addEventListener('click', ()=>{
  if(!lastProcessedDataURL) return;
  const a = document.createElement('a'); a.href = lastProcessedDataURL; a.download = 'enhanced.jpg'; a.click();
});

// Export video (unchanged from your code)
exportVideoBtn.addEventListener('click', async ()=>{
  // ...
});

undoBtn.addEventListener('click', ()=>{
  stopProcessingLoop();
  if(beforeCanvas && afterCanvas){
    afterCtx.clearRect(0,0,afterCanvas.width, afterCanvas.height);
    afterCtx.drawImage(beforeCanvas, 0, 0);
    afterDiv.innerHTML='';
    const afterVisual = document.createElement('img'); afterVisual.src = afterCanvas.toDataURL('image/jpeg',0.9); afterDiv.appendChild(afterVisual);
    lastProcessedDataURL = null;
    downloadImageBtn.disabled = true;
    exportVideoBtn.disabled = true;
    undoBtn.disabled = true;
  }
});

function showProgress(txt){ progress.hidden=false; progressText.textContent=txt||'Processing...'; }
function hideProgress(){ progress.hidden=true; progressText.textContent=''; }

compareSlider.addEventListener('input', ()=> afterDiv.style.width = compareSlider.value + '%');
afterDiv.style.width = compareSlider.value + '%';
resetState();
