// app.js — single top-1 prediction, fixed preview 400×250

const fileInput = document.getElementById('fileInput');
const previewBox = document.getElementById('previewBox');
const predictBtn = document.getElementById('predictBtn');
const statusEl = document.getElementById('status');
const resultCard = document.getElementById('resultCard');
const noResult = document.getElementById('noResult');
const predLabel = document.getElementById('predLabel');
const predConf = document.getElementById('predConf');
const nutritionDiv = document.getElementById('nutrition');

let currentFile = null;

fileInput.addEventListener('change', (e)=>{
  const f = e.target.files[0];
  if(!f) return;
  currentFile = f;
  const url = URL.createObjectURL(f);
  previewBox.innerHTML = `<img src="${url}" alt="preview" />`;
  statusEl.textContent = '';
  resultCard.classList.add('hidden');
  noResult.style.display = 'block';
});

// helper to show status
function setStatus(txt, isError=false){
  statusEl.textContent = txt;
  statusEl.style.color = isError ? '#b33' : '#6b5b86';
}

async function predict(){
  if(!currentFile){
    alert('Please upload an image first.');
    return;
  }

  setStatus('Uploading image & running model…');
  predictBtn.disabled = true;

  try{
    const fd = new FormData();
    fd.append('file', currentFile);

    const res = await fetch('/api/predict', {
      method:'POST',
      body: fd
    });

    if(!res.ok){
      // try to parse JSON error; if HTML comes, handle gracefully
      let txt;
      try{ txt = await res.json(); setStatus('Server: ' + (txt.error || 'error'), true); }
      catch(_){ setStatus('Server error: unexpected response', true); }
      predictBtn.disabled = false;
      return;
    }

    const data = await res.json();
    if(!data || !data.predictions || data.predictions.length === 0){
      setStatus('No predictions returned', true);
      predictBtn.disabled = false;
      return;
    }

    // show only top-1
    const top = data.predictions[0];
    predLabel.textContent = top.label;
    predConf.textContent = (top.prob*100).toFixed(2) + '%';

    // show nutrition
    setStatus('Fetching nutrition…');
    const nres = await fetch('/api/nutrition?food=' + encodeURIComponent(top.label));
    let nd = null;
    if(nres.ok){
      try{ nd = await nres.json(); } catch(e){ nd = null; }
    }

    if(nd && !nd.error && nd.data){
      const d = nd.data;
      nutritionDiv.innerHTML = `
        <p><strong>Calories:</strong> ${d["Calories (kcal)"] || d.Calories || 'N/A'}</p>
        <p><strong>Protein:</strong> ${d["Protein (g)"] || d.Protein || 'N/A'}</p>
        <p><strong>Carbs:</strong> ${d["Carbohydrates (g)"] || d.Carbs || 'N/A'}</p>
        <p><strong>Fats:</strong> ${d["Fats (g)"] || d.Fat || 'N/A'}</p>
      `;
    } else {
      nutritionDiv.innerHTML = `<div style="color:#6b5b86">No nutrition found for "${top.label}"</div>`;
    }

    // show result
    noResult.style.display = 'none';
    resultCard.classList.remove('hidden');
    setStatus('Prediction complete');
  }catch(err){
    console.error(err);
    setStatus('Prediction failed: ' + (err.message||err), true);
  }finally{
    predictBtn.disabled = false;
  }
}

predictBtn.addEventListener('click', predict);
