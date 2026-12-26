// Loaded only when a live simulation is unavailable, or for a direct
// screening link. This footage is captured from the same WebGPU renderer.
export async function showPreview(reason) {
  const page=document.createElement('main');
  page.id='preview';
  const sheet=document.createElement('link');
  sheet.rel='stylesheet';
  sheet.href=new URL('./preview.css',import.meta.url).href;
  document.head.appendChild(sheet);
  page.innerHTML=`
    <header>
      <h1><span>VESPER</span>Cloth Lab</h1>
      <p class="medium">Video preview</p>
    </header>
    <video controls playsinline preload="metadata" poster="./assets/cover.jpg"
      aria-label="A 32-second recording of the WebGPU simulation">
      <a href="./assets/studio.mp4">Watch the fitting demo</a>
    </video>
    <nav aria-label="Video chapters">
      <button data-time="0"><span>0:00</span> Boxers</button>
      <button data-time="14"><span>0:14</span> Shirt</button>
      <button data-time="26"><span>0:26</span> Sleeves</button>
    </nav>
    <footer>
      <p class="notice" role="status"></p>
      <a class="retry" href="./">Try interactive mode</a>
    </footer>
    <p class="summary">In this recording, a mannequin wears a shirt and boxers. Each garment moves to a hanger and back.
      Watch both hands emerge from the sleeves near the end.</p>
    <a class="download" href="./assets/studio.mp4" download>Save the video</a>`;
  const notice=page.querySelector('.notice');
  notice.textContent=reason || 'Explore a 32-second recording of the WebGPU fitting demo.';
  const video=page.querySelector('video');
  let objectURL;
  const chapters=page.querySelectorAll('button[data-time]');
  for(const button of chapters) button.disabled=true;
  const label=page.querySelector('.medium');
  label.textContent='Loading video preview…';
  document.body.replaceChildren(page);
  const url=new URL('../assets/studio.mp4',import.meta.url);
  // Loading the recording as an in-memory MP4 makes seeking reliable even
  // when the static origin always sends HTTP 200 for byte-range requests.
  video.addEventListener('loadedmetadata',()=>{
    label.textContent='Video preview';
    for (const button of chapters) button.disabled=false;
  });
  video.addEventListener('error',()=>{
    label.textContent='Video preview';
    notice.textContent='Video playback is unavailable. Save the film to watch it in a media player.';
  });
  for (const button of chapters) {
    button.addEventListener('click',()=>{
      video.currentTime=Number(button.dataset.time);
      video.play().catch(()=>{notice.textContent='Press Play on the video to continue.';});
    });
  }
  try {
    const file=await fetch(url);
    if (!file.ok) throw Error('Request failed');
    const mp4=new Blob([await file.arrayBuffer()],{type:'video/mp4'});
    objectURL=URL.createObjectURL(mp4);
    page.querySelector('.download').href=objectURL;
    page.querySelector('.download').download='VESPER-Cloth-Lab.mp4';
    video.src=objectURL;
  } catch {
    label.textContent='Video preview';
    notice.textContent='The video could not load. Check your connection and reload.';
  }
  window.addEventListener('pagehide',e=>{if(objectURL && !e.persisted) URL.revokeObjectURL(objectURL);});
}
