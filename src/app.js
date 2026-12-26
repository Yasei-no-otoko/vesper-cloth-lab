import {createUI} from './ui.js';
import {initStudio} from './studio.js';

const canvas=document.getElementById('studio');
const options=new URLSearchParams(location.search);
const ui=createUI((name,value)=>session?.action(name,value));
let session=null, failed=false, gpu=null;
async function fallback(reason,error) {
  if (failed) return;
  failed=true;
  if (error) console.error('VESPER',error);
  session?.dispose();
  if (!session) gpu?.destroy();
  delete window.vesper;
  ui.error(reason);
  try {
    const {showPreview}=await import('./preview.js');
    await showPreview(reason);
  } catch { ui.error(reason); }
}

async function start() {
  ui.loading('Opening the studio…');
  if (options.get('preview')==='1') return fallback('This is a recording of the 32-second WebGPU simulation.');
  if (!navigator.gpu || !globalThis.WebAssembly || !globalThis.DecompressionStream)
    return fallback('This browser cannot run the interactive WebGPU simulation.');
  const adapter=await navigator.gpu.requestAdapter();
  if (!adapter || adapter.info?.isFallbackAdapter || (!adapter.info && adapter.isFallbackAdapter))
    return fallback('Hardware WebGPU is unavailable in this browser.');
  gpu=await adapter.requestDevice({label:'VESPER Cloth Lab'});
  gpu.lost.then(info=>{
    if (info.reason!=='destroyed') fallback('The graphics connection was interrupted. Reload to restart.',info.message);
  });
  gpu.addEventListener('uncapturederror',e=>{
    e.preventDefault();
    fallback('The graphics device could not complete the simulation.',e.error);
  });
  session=await initStudio({canvas,device:gpu,ui,
    onFailure:error=>fallback('The studio stopped unexpectedly. Reload to restart.',error)});
  if (failed) {session.dispose();return;}
  window.vesper=session.controls;
  if (options.get('view')==='shirt') session.action('shirt',true);
  if (options.get('view')==='boxers') session.action('shirt',false);
  if (options.get('demo')==='sleeves') session.action('cycle');
  if (options.get('full')==='1') session.action('full',true);
  if (options.get('clean')==='1') session.action('hidden',true);
  window.dispatchEvent(new Event('vesper-ready'));
  session.launch();
}
start().catch(error=>fallback('The studio could not start. Please try again.',error));
