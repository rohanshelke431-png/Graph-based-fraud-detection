// Global State
const state = {
    models: [],
    analysisResult: null,
    network: null,
    chart: null,
    dataLoaded: false
};

function updateRunButtonState() {
    const model = document.getElementById('modelSelect')?.value;
    const btn = document.getElementById('runBtn');
    if (btn) {
        btn.disabled = !(model && state.dataLoaded);
        if (btn.disabled) btn.classList.add('opacity-50');
        else btn.classList.remove('opacity-50');
    }
}

// 1. Model Initialization
async function fetchModels() {
    const select = document.getElementById('modelSelect');
    try {
        const response = await fetch('/models');
        const models = await response.json();
        state.models = models;
        if (select) {
            select.innerHTML = '<option value="">Select a model...</option>' + 
                models.map(m => `<option value="${m}">${m.toUpperCase()}</option>`).join('');
            select.addEventListener('change', updateRunButtonState);
        }
    } catch (err) { console.error(err); }
}

function showStatus(msg, color) {
    const status = document.getElementById('uploadStatus');
    if (!status) return;
    status.textContent = msg;
    status.className = `mt-4 text-center text-sm font-medium text-${color}-400`;
    status.classList.remove('hidden');
}

// 3. File Upload Handlers
document.getElementById('fileZip')?.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const formData = new FormData();
    formData.append('file', file);
    showLoading(true, "Extracting Archive...");
    try {
        const response = await fetch('/upload_zip', { method: 'POST', body: formData });
        const result = await response.json();
        if (response.ok) {
            state.dataLoaded = true;
            showStatus(`✅ ZIP loaded: ${result.rows} nodes`, 'blue');
            updateRunButtonState();
        } else { showStatus('❌ ' + (result.detail || 'ZIP upload failed'), 'red'); }
    } catch (err) { showStatus('❌ ZIP upload failed', 'red'); }
    finally { showLoading(false); }
});

window.handleMultiUpload = async function() {
    const f1 = document.getElementById('fileFeatures')?.files[0];
    const f2 = document.getElementById('fileEdges')?.files[0];
    const f3 = document.getElementById('fileClasses')?.files[0];
    if (!f1 || !f2 || !f3) {
        alert("Please select ALL THREE files (Features, Edges, and Classes CSVs) before uploading.");
        return;
    }
    const formData = new FormData();
    formData.append('features', f1);
    formData.append('edges', f2);
    formData.append('classes', f3);
    showLoading(true, "Uploading CSV Files...");
    try {
        const response = await fetch('/upload_files', { method: 'POST', body: formData });
        const result = await response.json();
        if (response.ok) {
            state.dataLoaded = true;
            showStatus(`✅ CSVs loaded: ${result.rows} nodes`, 'purple');
            alert("All files uploaded successfully!");
            updateRunButtonState();
        } else { showStatus('❌ ' + (result.detail || 'Upload failed'), 'red'); }
    } catch (err) { showStatus('❌ Upload failed', 'red'); }
    finally { showLoading(false); }
};

document.getElementById('runBtn')?.addEventListener('click', async () => {
    const model = document.getElementById('modelSelect').value;
    if (!model) return;
    showLoading(true, "Executing Model Engine...");
    try {
        const response = await fetch('/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model })
        });
        if (response.ok) window.location.href = '/results';
        else alert("Analysis failed.");
    } catch (err) { alert("Connection error."); }
    finally { showLoading(false); }
});

function showLoading(show, text = "") {
    const overlay = document.getElementById('loadingOverlay');
    if (!overlay) return;
    if (show) {
        const h2 = overlay.querySelector('h2');
        if (h2) h2.textContent = text;
        overlay.classList.remove('hidden');
    } else { overlay.classList.add('hidden'); }
}

async function renderResults() {
    showLoading(true, "Fetching Analysis Results...");
    try {
        const response = await fetch('/result_data');
        if (!response.ok) { window.location.href = '/dashboard'; return; }
        const result = await response.json();
        state.analysisResult = result;

        document.getElementById('statFraudCount').textContent = result.stats.fraud_count.toLocaleString();
        document.getElementById('statPercentage').textContent = result.stats.fraud_percentage + '%';
        document.getElementById('statModelName').textContent = result.stats.model.toUpperCase();

        const ctx = document.getElementById('distributionChart').getContext('2d');
        new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['Fraud', 'Normal'],
                datasets: [{
                    data: [result.stats.fraud_count, result.stats.total - result.stats.fraud_count],
                    backgroundColor: ['#ef4444', '#3b82f6'],
                    borderWidth: 0
                }]
            },
            options: { plugins: { legend: { display: false } }, cutout: '80%', responsive: true, maintainAspectRatio: false }
        });

        const container = document.getElementById('networkGraph');
        const data = {
            nodes: new vis.DataSet(result.nodes),
            edges: new vis.DataSet(result.edges)
        };
        const options = {
            nodes: { 
                shape: 'dot', 
                borderWidth: 0,
                font: { size: 0 } // Hide text for dense graph
            },
            edges: { 
                width: 0.5, 
                color: { color: '#334155', opacity: 0.2 },
                smooth: false 
            },
            physics: {
                enabled: true,
                solver: 'forceAtlas2Based',
                forceAtlas2Based: {
                    gravitationalConstant: -50,
                    centralGravity: 0.01,
                    springLength: 100,
                    springConstant: 0.08,
                    avoidOverlap: 1
                },
                stabilization: { iterations: 100 }
            },
            interaction: { hover: true, tooltipDelay: 200 }
        };
        state.network = new vis.Network(container, data, options);
        state.network.on("click", (params) => {
            if (params.nodes.length > 0) showNodeDetails(params.nodes[0]);
        });
    } catch (err) { console.error(err); window.location.href = '/dashboard'; }
    finally { showLoading(false); }
}

function showNodeDetails(nodeId) {
    const nodeData = state.analysisResult.details.find(d => d.txId == nodeId);
    if (!nodeData) return;
    const panel = document.getElementById('nodeDetailPanel');
    document.getElementById('detailTxId').textContent = nodeData.txId;
    const prob = Math.round(nodeData.probability * 100);
    document.getElementById('detailProbText').textContent = prob + '%';
    document.getElementById('detailProbBar').style.width = prob + '%';
    document.getElementById('detailProbBar').className = `h-full transition-all duration-1000 ${prob > 50 ? 'bg-red-500' : 'bg-blue-500'}`;
    const badge = document.getElementById('detailStatusBadge');
    badge.textContent = nodeData.prediction === 1 ? 'FRAUD' : 'NORMAL';
    badge.className = `px-3 py-1 rounded-full text-xs font-bold uppercase ${nodeData.prediction === 1 ? 'bg-red-500/20 text-red-400' : 'bg-blue-500/20 text-blue-400'}`;
    const list = document.getElementById('explanationsList');
    list.innerHTML = nodeData.explanations.map(exp => `
        <div class="flex gap-3 p-4 rounded-xl bg-slate-900/80 border border-slate-800">
            <div class="text-blue-400 mt-1">
                <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg>
            </div>
            <p class="text-sm text-slate-300 leading-relaxed">${exp}</p>
        </div>
    `).join('');
    panel.classList.remove('translate-x-[400px]');
}

window.closeDetail = function() { document.getElementById('nodeDetailPanel').classList.add('translate-x-[400px]'); };
