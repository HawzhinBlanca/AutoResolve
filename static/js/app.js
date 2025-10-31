// AutoResolve GUI - Main Application
const API_BASE = window.location.origin;
let currentTaskId = null;
let ws = null;

// DOM Elements
const uploadSection = document.getElementById('uploadSection');
const processingSection = document.getElementById('processingSection');
const resultsSection = document.getElementById('resultsSection');
const errorSection = document.getElementById('errorSection');

const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const browseBtn = document.getElementById('browseBtn');

const videoFileName = document.getElementById('videoFileName');
const processingStatus = document.getElementById('processingStatus');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const logOutput = document.getElementById('logOutput');
const cancelBtn = document.getElementById('cancelBtn');

const newVideoBtn = document.getElementById('newVideoBtn');
const retryBtn = document.getElementById('retryBtn');
const errorMessage = document.getElementById('errorMessage');

const exportEDL = document.getElementById('exportEDL');
const exportFCPXML = document.getElementById('exportFCPXML');
const exportJSON = document.getElementById('exportJSON');

const LOG_MAX_ENTRIES = 200;
let statusInterval = null;

// Check Server Status
async function checkServerStatus() {
    try {
        const response = await fetch(`${API_BASE}/api/health`);
        const data = await response.json();
        document.getElementById('serverStatus').style.background = '#10b981';
        document.getElementById('serverStatusText').textContent = 'Server online';
        document.getElementById('serverStatusDescription').textContent = `Server healthy, uptime ${data.uptime || 'unknown'}`;
        console.log('Server status:', data);
    } catch (error) {
        document.getElementById('serverStatus').style.background = '#ef4444';
        document.getElementById('serverStatusText').textContent = 'Server offline';
        document.getElementById('serverStatusDescription').textContent = 'Server is currently unreachable';
        console.error('Server offline:', error);
    }
}

// Upload Handlers
browseBtn.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

// Drag and Drop
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    
    if (e.dataTransfer.files.length > 0) {
        handleFile(e.dataTransfer.files[0]);
    }
});

dropZone.addEventListener('keydown', (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && fileInput) {
        e.preventDefault();
        fileInput.click();
    }
});

// Handle File Upload
async function handleFile(file) {
    if (!file.type.startsWith('video/')) {
        alert('Please select a video file');
        return;
    }

    if (file.size > 2 * 1024 * 1024 * 1024) {
        alert('File size must be less than 2GB');
        return;
    }

    videoFileName.textContent = file.name;
    showSection('processing');
    addLog(`📁 Selected: ${file.name} (${formatFileSize(file.size)})`);

    try {
        // Upload file and start processing
        const formData = new FormData();
        formData.append('file', file);

        addLog('📤 Uploading video...');
        processingStatus.textContent = 'Uploading';

        const uploadResponse = await fetch(`${API_BASE}/api/upload`, {
            method: 'POST',
            body: formData
        });

        if (!uploadResponse.ok) {
            throw new Error('Upload failed');
        }

        const uploadData = await uploadResponse.json();
        const videoPath = uploadData.path;

        addLog('✅ Upload complete');
        addLog('🚀 Starting processing pipeline...');

        // Start processing
        const processResponse = await fetch(`${API_BASE}/api/pipeline/start`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ video_path: videoPath })
        });

        if (!processResponse.ok) {
            throw new Error('Failed to start processing');
        }

        const processData = await processResponse.json();
        currentTaskId = processData.task_id;

        addLog(`🎯 Task ID: ${currentTaskId}`);
        connectWebSocket(currentTaskId);

    } catch (error) {
        showError(error.message);
        addLog(`❌ Error: ${error.message}`, 'error');
    }
}

// WebSocket Connection
function connectWebSocket(taskId) {
    const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${wsProtocol}//${window.location.host}/ws/${taskId}`;
    
    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
        addLog('🔗 Connected to live updates');
        stopStatusPolling();
    };

    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        handleWebSocketMessage(data);
    };

    ws.onerror = (error) => {
        console.error('WebSocket error:', error);
        pollStatus(taskId);
    };

    ws.onclose = () => {
        addLog('🔌 Disconnected from live updates');
        pollStatus(taskId);
    };
}

// Handle WebSocket Messages
function handleWebSocketMessage(data) {
    if (data.progress !== undefined) {
        updateProgress(data.progress);
    }

    if (data.stage) {
        updateStage(data.stage);
    }

    if (data.message) {
        addLog(data.message);
    }

    if (data.status === 'completed') {
        addLog('🎉 Processing complete!', 'success');
        stopStatusPolling();
        setTimeout(() => fetchResults(currentTaskId), 1000);
    }

    if (data.status === 'failed') {
        showError(data.error || 'Processing failed');
    }
}

// Poll Status (fallback)
async function pollStatus(taskId) {
    if (!taskId || statusInterval) return;

    const maxAttempts = 600; // 10 minutes
    let attempts = 0;

    statusInterval = setInterval(async () => {
        try {
            const response = await fetch(`${API_BASE}/api/pipeline/status/${taskId}`);
            const data = await response.json();

            if (data.status === 'completed') {
                stopStatusPolling();
                fetchResults(taskId);
            } else if (data.status === 'failed') {
                stopStatusPolling();
                showError(data.error || 'Processing failed');
            }

            if (attempts++ > maxAttempts) {
                stopStatusPolling();
                showError('Processing timeout');
            }
        } catch (error) {
            console.error('Status poll error:', error);
        }
    }, 1000);
}

// Fetch Results
async function fetchResults(taskId) {
    try {
        const response = await fetch(`${API_BASE}/api/pipeline/status/${taskId}`);
        const data = await response.json();

        if (data.status === 'completed' && data.result) {
            displayResults(data.result);
        } else {
            showError('No results available');
        }
    } catch (error) {
        showError('Failed to fetch results');
    }
}

// Display Results
function displayResults(result) {
    showSection('results');

    // Update metrics
    const perf = result.performance || {};
    document.getElementById('metricRTF').textContent = `${Math.round(perf.realtime_factor || 0)}x`;
    document.getElementById('metricTime').textContent = `${(perf.processing_time || 0).toFixed(1)}s`;
    document.getElementById('metricClips').textContent = result.timeline_clips || 0;
    document.getElementById('metricMemory').textContent = `${Math.round(perf.memory_peak_mb || 0)} MB`;

    // Display timeline
    const timelineList = document.getElementById('timelineList');
    timelineList.innerHTML = '';

    if (result.timeline_data && result.timeline_data.length > 0) {
        result.timeline_data.forEach((clip, index) => {
            const clipEl = document.createElement('div');
            clipEl.className = 'timeline-clip';
            clipEl.setAttribute('role', 'listitem');
            clipEl.innerHTML = `
                <div class="clip-info">
                    <strong>Clip ${index + 1}</strong>
                    <div class="clip-time">
                        ${formatTime(clip.start)} → ${formatTime(clip.end)} (${(clip.duration || 0).toFixed(2)}s)
                    </div>
                </div>
            `;
            timelineList.appendChild(clipEl);
        });
    } else {
        timelineList.innerHTML = '<p style="color: var(--text-secondary);">No timeline clips available</p>';
    }
}

// Update Progress
function updateProgress(progress) {
    const percent = Math.round(progress * 100);
    progressFill.style.width = `${percent}%`;
    progressText.textContent = `${percent}%`;
    const progressBar = document.getElementById('progressBar');
    if (progressBar) {
        progressBar.setAttribute('aria-valuenow', percent.toString());
        progressBar.setAttribute('aria-valuetext', `${percent}% complete`);
    }
}

// Update Stage
function updateStage(stageName) {
    const stageMap = {
        'silence_detection': 'stage-silence',
        'scene_analysis': 'stage-scene',
        'broll_selection': 'stage-broll',
        'timeline_generation': 'stage-timeline'
    };

    const stageId = stageMap[stageName];
    if (stageId) {
        Object.values(stageMap).forEach(id => {
            const el = document.getElementById(id);
            if (!el) return;
            if (id === stageId) {
                el.classList.add('active');
                el.setAttribute('aria-current', 'step');
            } else if (el.classList.contains('active')) {
                el.classList.remove('active');
                el.classList.add('completed');
                el.removeAttribute('aria-current');
            }
        });
    }

    processingStatus.textContent = stageName.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase());
}

// Add Log Entry
function addLog(message, type = 'info') {
    const entry = document.createElement('div');
    entry.className = `log-entry ${type}`;
    entry.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
    logOutput.appendChild(entry);

    while (logOutput.children.length > LOG_MAX_ENTRIES) {
        logOutput.removeChild(logOutput.firstChild);
    }
    logOutput.scrollTop = logOutput.scrollHeight;
}

// Export Functions
exportEDL.addEventListener('click', () => exportTimeline('edl'));
exportFCPXML.addEventListener('click', () => exportTimeline('fcpxml'));
exportJSON.addEventListener('click', () => exportTimeline('json'));

async function exportTimeline(format) {
    try {
        const response = await fetch(`${API_BASE}/api/export/${format}?task_id=${currentTaskId}`, {
            method: 'POST'
        });

        if (!response.ok) throw new Error('Export failed');

        const data = await response.json();
        
        if (format === 'json') {
            downloadJSON(data, `timeline_${currentTaskId}.json`);
        } else {
            // Trigger download
            window.location.href = `${API_BASE}/api/export/${format}/${currentTaskId}`;
        }

        addLog(`✅ Exported as ${format.toUpperCase()}`, 'success');
    } catch (error) {
        alert(`Export failed: ${error.message}`);
    }
}

// Cancel Processing
cancelBtn.addEventListener('click', async () => {
    if (confirm('Are you sure you want to cancel processing?')) {
        try {
            await fetch(`${API_BASE}/api/pipeline/cancel/${currentTaskId}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
            });
            
            if (ws) ws.close();
            stopStatusPolling();
            showSection('upload');
        } catch (error) {
            console.error('Cancel failed:', error);
        }
    }
});

// Reset Handlers
newVideoBtn.addEventListener('click', () => showSection('upload'));
retryBtn.addEventListener('click', () => showSection('upload'));

// Show Section
function showSection(section) {
    uploadSection.classList.add('hidden');
    processingSection.classList.add('hidden');
    resultsSection.classList.add('hidden');
    errorSection.classList.add('hidden');

    if (section === 'upload') {
        uploadSection.classList.remove('hidden');
        fileInput.value = '';
        currentTaskId = null;
        if (ws) ws.close();
        stopStatusPolling();
    } else if (section === 'processing') {
        processingSection.classList.remove('hidden');
        progressFill.style.width = '0%';
        progressText.textContent = '0%';
        logOutput.innerHTML = '';
        // Reset stages
        document.querySelectorAll('.stage').forEach(stage => {
            stage.classList.remove('active', 'completed');
            stage.removeAttribute('aria-current');
        });
        const firstStage = document.getElementById('stage-silence');
        if (firstStage) {
            firstStage.classList.add('active');
            firstStage.setAttribute('aria-current', 'step');
        }
    } else if (section === 'results') {
        resultsSection.classList.remove('hidden');
        if (ws) ws.close();
        stopStatusPolling();
    } else if (section === 'error') {
        errorSection.classList.remove('hidden');
        if (ws) ws.close();
        stopStatusPolling();
    }
}

function stopStatusPolling() {
    if (statusInterval) {
        clearInterval(statusInterval);
        statusInterval = null;
    }
}

// Show Error
function showError(message) {
    errorMessage.textContent = message;
    showSection('error');
}

// Utility Functions
function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    if (bytes < 1024 * 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
}

function formatTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = (seconds % 60).toFixed(2);
    return `${mins}:${secs.padStart(5, '0')}`;
}

function downloadJSON(data, filename) {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
}

// Initialize
checkServerStatus();
setInterval(checkServerStatus, 30000); // Check every 30s
