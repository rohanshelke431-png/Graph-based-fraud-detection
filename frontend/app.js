// Global State
const state = {
    models: [],
    analysisResult: null,
    network: null,
    chart: null
};

const BASE_URL = 'http://localhost:8000';

// Authentication Check
if (!localStorage.getItem('auth') && !window.location.pathname.includes('login.html')) {
    window.location.href = 'login.html';
}

function logout() {
    localStorage.removeItem('auth');
    window.location.href = 'login.html';
}

// 1. Model Initialization
async function fetchModels() {
    try {
        const response = await fetch(`${BASE_URL}/models`);
        const models = await response.json();
        state.models = models;
        
        const select = document.getElementById('modelSelect');
        if (select) {
            select.innerHTML = '<option value="">Select a model...</option>' + 
                models.map(m => `<option value="${m}">${m.toUpperCase()}</option>`).join('');
            
            select.addEventListener('change', () => {
                document.getElementById('runBtn').disabled = !select.value;
            });
        }
    } catch (err) {
        console.error("Failed to fetch models", err);
    }
}

// 2. Data Ingestion
async function loadDemo() {
    showLoading(true, "Loading Sample Data...");
    try {
        const response = await fetch(`${BASE_URL}/demo_data`);
        const result = await response.json();
        showStatus(`Demo loaded: ${result.rows} transactions`, 'emerald');
        document.getElementById('runBtn').disabled = !document.getElementById('modelSelect').value;
    } catch (err) {
        showStatus('Failed to load demo', 'red');
    } finally {
        showLoading(false);
    }
}

// Helper: Show status message
function showStatus(msg, color) {
    const status = document.getElementById('uploadStatus');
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
        const response = await fetch(`${BASE_URL}/upload_zip`, {
            method: 'POST',
            body: formData
        });
        const result = await response.json();
        showStatus(`ZIP loaded: ${result.rows} nodes`, 'blue');
    } catch (err) {
        showStatus('ZIP upload failed', 'red');
    } finally {
        showLoading(false);
    }
});

// 4. Analysis execution
document.getElementById('runBtn')?.addEventListener('click', async () => {
    const model = document.getElementById('modelSelect').value;
    if (!model) return;

    showLoading(true, "Executing Model Engine...");
    try {
        const response = await fetch(`${BASE_URL}/analyze`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model })
        });
        
        const result = await response.json();
        sessionStorage.setItem('lastResult', JSON.stringify(result));
        window.location.href = 'results.html';
    } catch (err) {
        alert("Analysis failed. Check console.");
        console.error(err);
    } finally {
        showLoading(false);
    }
});

function showLoading(show, text = "") {
    const overlay = document.getElementById('loadingOverlay');
    if (!overlay) return;
    if (show) {
        overlay.querySelector('h2').textContent = text;
        overlay.classList.remove('hidden');
    } else {
        overlay.classList.add('hidden');
    }
}

// 5. Results Rendering
function renderResults() {
    const raw = sessionStorage.getItem('lastResult');
    if (!raw) {
        window.location.href = 'dashboard.html';
        return;
    }
    const result = JSON.parse(raw);
    state.analysisResult = result;

    // Update Stats
    document.getElementById('statFraudCount').textContent = result.stats.fraud_count;
    document.getElementById('statPercentage').textContent = result.stats.fraud_percentage + '%';
    document.getElementById('statModelName').textContent = result.stats.model;

    // Render Distribution Chart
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
        options: {
            plugins: { legend: { display: false } },
            cutout: '80%'
        }
    });

    // Render Network Graph
    const container = document.getElementById('networkGraph');
    const data = {
        nodes: new vis.DataSet(result.nodes),
        edges: new vis.DataSet(result.edges)
    };
    const options = {
        nodes: { shape: 'dot', size: 16 },
        edges: { width: 1, smooth: { type: 'continuous' } },
        physics: {
            stabilization: true,
            barnesHut: { gravitationalConstant: -2000, centralGravity: 0.3, springLength: 95 }
        }
    };
    
    state.network = new vis.Network(container, data, options);

    // Handle Node Click
    state.network.on("click", function (params) {
        if (params.nodes.length > 0) {
            const nodeId = params.nodes[0];
            showNodeDetails(nodeId);
        }
    });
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
        <div class="flex gap-3 p-3 rounded-xl bg-slate-800/50 border border-slate-700/50">
            <div class="text-blue-400 mt-1">
                <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg>
            </div>
            <p class="text-sm text-slate-300 leading-relaxed">${exp}</p>
        </div>
    `).join('');

    panel.classList.remove('translate-x-[400px]');
}

function closeDetail() {
    document.getElementById('nodeDetailPanel').classList.add('translate-x-[400px]');
}
