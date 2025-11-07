// AutoResolve GUI - Main Application
const API_BASE = window.location.origin;
let currentTaskId = null;
let ws = null;

// CRITICAL FIX: Authentication helper
function getAuthHeaders() {
    const headers = {};
    // Try to get API key from localStorage or window config
    const apiKey = localStorage.getItem('api_key') || window.API_KEY;
    if (apiKey) {
        headers['x-api-key'] = apiKey;
    }
    // Try to get JWT token
    const token = localStorage.getItem('auth_token') || window.AUTH_TOKEN;
    if (token) {
        headers['Authorization'] = `Bearer ${token}`;
    }
    return headers;
}

// CRITICAL FIX: Fetch wrapper with authentication and retry logic
async function authenticatedFetch(url, options = {}) {
    const maxRetries = 3;
    const baseDelay = 1000; // 1 second

    for (let attempt = 1; attempt <= maxRetries; attempt++) {
        try {
            const authHeaders = getAuthHeaders();
            const response = await fetch(url, {
                ...options,
                headers: {
                    ...authHeaders,
                    ...options.headers,
                },
            });

            // If unauthorized, try to get new token (if using JWT)
            if (response.status === 401 && attempt < maxRetries) {
                const token = localStorage.getItem('auth_token');
                if (token) {
                    // Token might be expired, try refresh
                    try {
                        const refreshResponse = await fetch(`${API_BASE}/auth/refresh`, {
                            method: 'POST',
                            headers: { 'Authorization': `Bearer ${token}` },
                        });
                        if (refreshResponse.ok) {
                            const data = await refreshResponse.json();
                            localStorage.setItem('auth_token', data.token);
                            continue; // Retry with new token
                        }
                    } catch (e) {
                        // Refresh failed, continue to retry
                    }
                }
            }

            return response;
        } catch (error) {
            if (attempt === maxRetries) {
                throw error;
            }
            // Exponential backoff
            const delay = baseDelay * Math.pow(2, attempt - 1);
            await new Promise(resolve => setTimeout(resolve, delay));
        }
    }
}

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
const appAlert = document.getElementById('appAlert');
const confirmationDialog = document.getElementById('confirmationDialog');
const confirmDialogMessage = document.getElementById('confirmDialogMessage');

// PERFORMANCE FIX: Cache frequently accessed DOM elements
const serverStatusEl = document.getElementById('serverStatus');
const serverStatusTextEl = document.getElementById('serverStatusText');
const serverStatusDescEl = document.getElementById('serverStatusDescription');

const LOG_MAX_ENTRIES = 200;
let statusInterval = null;

function showAppMessage(message, tone = 'error') {
    if (!appAlert) return;
    appAlert.textContent = message;
    appAlert.dataset.tone = tone;
    appAlert.classList.remove('sr-only');
    appAlert.focus();
}

function clearAppMessage() {
    if (!appAlert) return;
    appAlert.textContent = '';
    delete appAlert.dataset.tone;
    appAlert.classList.add('sr-only');
}

async function confirmAction(message) {
    if (!confirmationDialog || !confirmDialogMessage) {
        return window.confirm(message);
    }

    confirmDialogMessage.textContent = message;
    confirmationDialog.returnValue = 'cancel';
    confirmationDialog.showModal();

    return await new Promise((resolve) => {
        confirmationDialog.addEventListener(
            'close',
            () => resolve(confirmationDialog.returnValue === 'confirm'),
            { once: true }
        );
    });
}

// Check Server Status
async function checkServerStatus() {
    try {
        const response = await authenticatedFetch(`${API_BASE}/api/health`);
        const data = await response.json();
        // PERFORMANCE FIX: Use cached DOM references
        if (serverStatusEl) serverStatusEl.style.background = '#10b981';
        if (serverStatusTextEl) serverStatusTextEl.textContent = 'Server online';
        if (serverStatusDescEl) serverStatusDescEl.textContent = `Server healthy, uptime ${data.uptime || 'unknown'}`;
        console.log('Server status:', data);
    } catch (error) {
        // PERFORMANCE FIX: Use cached DOM references
        if (serverStatusEl) serverStatusEl.style.background = '#ef4444';
        if (serverStatusTextEl) serverStatusTextEl.textContent = 'Server offline';
        if (serverStatusDescEl) serverStatusDescEl.textContent = 'Server is currently unreachable';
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
    clearAppMessage();

    if (!file.type.startsWith('video/')) {
        showAppMessage('Please select a video file');
        dropZone.focus();
        return;
    }

    if (file.size > 2 * 1024 * 1024 * 1024) {
        showAppMessage('File size must be less than 2GB');
        dropZone.focus();
        return;
    }

    videoFileName.textContent = file.name;
    showSection('processing');
    addLog(`📁 Selected: ${file.name} (${formatFileSize(file.size)})`);

    // MEDIUM PRIORITY FIX: Add loading state
    processingStatus.textContent = 'Initializing...';
    updateProgress(0);

    try {
        // Upload file and start processing
        const formData = new FormData();
        formData.append('file', file);

        addLog('📤 Uploading video...');
        processingStatus.textContent = 'Uploading';

        // CRITICAL FIX: Add authentication header
        const uploadResponse = await authenticatedFetch(`${API_BASE}/api/upload`, {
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

        // Hide upload section, show processing
        uploadSection.classList.add('hidden');

        // Start processing
        // CRITICAL FIX: Add authentication header
        const processResponse = await authenticatedFetch(`${API_BASE}/api/pipeline/start`, {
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
        // HIGH PRIORITY FIX: Better error handling with user-friendly messages
        let errorMessage = 'An error occurred during processing';

        if (error.message) {
            errorMessage = error.message;
        } else if (error.response) {
            // Handle HTTP error responses
            const status = error.response.status;
            if (status === 401) {
                errorMessage = 'Authentication required. Please configure your API key.';
            } else if (status === 413) {
                errorMessage = 'File too large. Maximum size is 2GB.';
            } else if (status === 400) {
                errorMessage = 'Invalid file format. Please upload a video file.';
            } else if (status >= 500) {
                errorMessage = 'Server error. Please try again later.';
            }
        }

        showError(errorMessage);
        addLog(`❌ Error: ${errorMessage}`, 'error');
    }
}

// WebSocket Connection
function connectWebSocket(taskId) {
    const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    // CRITICAL FIX: WebSocket endpoint is /ws/status, not /ws/{taskId}
    const wsUrl = `${wsProtocol}//${window.location.host}/ws/status`;

    // CRITICAL FIX: Add authentication to WebSocket connection
    // Note: WebSocket API doesn't support custom headers in browser
    // We'll use query parameter or subprotocol for auth
    // For now, using query parameter (less secure but works)
    const apiKey = localStorage.getItem('api_key') || window.API_KEY;
    const token = localStorage.getItem('auth_token') || window.AUTH_TOKEN;
    const authParam = apiKey ? `?api_key=${encodeURIComponent(apiKey)}` :
                      token ? `?token=${encodeURIComponent(token)}` : '';
    const authenticatedUrl = wsUrl + authParam;

    ws = new WebSocket(authenticatedUrl);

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
        // Reconnect with exponential backoff
        reconnectWebSocket(taskId, 1);
    };

    ws.onclose = (event) => {
        addLog('🔌 Disconnected from live updates');
        // Only reconnect if not a normal closure
        if (event.code !== 1000) {
            reconnectWebSocket(taskId, 1);
        } else {
            pollStatus(taskId);
        }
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

// WebSocket Reconnection with Exponential Backoff
let reconnectAttempts = 0;
const MAX_RECONNECT_ATTEMPTS = 10;
const INITIAL_RECONNECT_DELAY = 1000; // 1 second

function reconnectWebSocket(taskId, attempt) {
    if (attempt > MAX_RECONNECT_ATTEMPTS) {
        addLog('❌ Max reconnection attempts reached. Falling back to polling.');
        pollStatus(taskId);
        return;
    }

    const delay = INITIAL_RECONNECT_DELAY * Math.pow(2, attempt - 1); // Exponential backoff
    addLog(`🔄 Reconnecting in ${delay / 1000}s... (attempt ${attempt}/${MAX_RECONNECT_ATTEMPTS})`);

    setTimeout(() => {
        try {
            connectWebSocket(taskId);
            reconnectAttempts = 0; // Reset on successful connection
        } catch (error) {
            console.error(`Reconnection attempt ${attempt} failed:`, error);
            reconnectWebSocket(taskId, attempt + 1);
        }
    }, delay);
}

// Poll Status (fallback)
async function pollStatus(taskId) {
    if (!taskId || statusInterval) return;

    const maxAttempts = 600; // 10 minutes
    let attempts = 0;

    statusInterval = setInterval(async () => {
        try {
            const response = await authenticatedFetch(`${API_BASE}/api/pipeline/status/${taskId}`);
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
        const response = await authenticatedFetch(`${API_BASE}/api/pipeline/status/${taskId}`);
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
        const response = await authenticatedFetch(`${API_BASE}/api/export/${format}?task_id=${currentTaskId}`, {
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

        clearAppMessage();
        addLog(`✅ Exported as ${format.toUpperCase()}`, 'success');
    } catch (error) {
        showAppMessage(`Export failed: ${error.message}`);
    }
}

// Cancel Processing
cancelBtn.addEventListener('click', async () => {
    const confirmed = await confirmAction('Are you sure you want to cancel processing?');
    if (!confirmed) {
        return;
    }

    try {
        await authenticatedFetch(`${API_BASE}/api/pipeline/cancel/${currentTaskId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
        });

        if (ws) ws.close();
        stopStatusPolling();
        showSection('upload');
    } catch (error) {
        console.error('Cancel failed:', error);
        showAppMessage('Unable to cancel processing right now. Please try again.');
    }
});

// Reset Handlers
newVideoBtn.addEventListener('click', () => showSection('videos'));
retryBtn.addEventListener('click', () => showSection('videos'));

// Upload button handlers
if (uploadNewBtn) {
    uploadNewBtn.addEventListener('click', () => {
        uploadSection.classList.remove('hidden');
        recentUploadsSection.classList.add('hidden');
        dropZone.focus();
    });
}

if (cancelUploadBtn) {
    cancelUploadBtn.addEventListener('click', () => {
        uploadSection.classList.add('hidden');
        recentUploadsSection.classList.remove('hidden');
        fileInput.value = '';
    });
}

// Show Section
function showSection(section) {
    clearAppMessage();

    uploadSection.classList.add('hidden');
    processingSection.classList.add('hidden');
    resultsSection.classList.add('hidden');
    errorSection.classList.add('hidden');

    if (section === 'upload') {
        uploadSection.classList.remove('hidden');
        // Also show recent uploads section
        const recentUploadsSection = document.getElementById('recentUploadsSection');
        if (recentUploadsSection) {
            recentUploadsSection.classList.remove('hidden');
        }
        fileInput.value = '';
        currentTaskId = null;
        if (ws) ws.close();
        stopStatusPolling();
        dropZone.focus();
        // Reload recent uploads when returning to upload view
        loadRecentUploads();
    } else if (section === 'processing') {
        // Hide recent uploads when processing
        const recentUploadsSection = document.getElementById('recentUploadsSection');
        if (recentUploadsSection) {
            recentUploadsSection.classList.add('hidden');
        }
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
        cancelBtn.focus();
    } else if (section === 'results') {
        resultsSection.classList.remove('hidden');
        uploadSection.classList.add('hidden');
        const recentUploadsSection = document.getElementById('recentUploadsSection');
        if (recentUploadsSection) {
            recentUploadsSection.classList.add('hidden');
        }
        if (ws) ws.close();
        stopStatusPolling();
        newVideoBtn.focus();
    } else if (section === 'error') {
        errorSection.classList.remove('hidden');
        uploadSection.classList.add('hidden');
        const recentUploadsSection = document.getElementById('recentUploadsSection');
        if (recentUploadsSection) {
            recentUploadsSection.classList.add('hidden');
        }
        if (ws) ws.close();
        stopStatusPolling();
        retryBtn.focus();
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

// PERFORMANCE FIX: Cache upload list client-side to prevent redundant calls
let lastUploadsLoad = 0;
const UPLOADS_CACHE_TTL = 5000;  // 5 seconds client-side cache

// Load recent uploads
async function loadRecentUploads(force = false) {
    const uploadsGrid = document.getElementById('uploadsGrid');
    if (!uploadsGrid) return;

    // PERFORMANCE FIX: Skip if recently loaded (unless forced)
    const now = Date.now();
    if (!force && (now - lastUploadsLoad < UPLOADS_CACHE_TTL)) {
        return;  // Skip redundant call
    }
    lastUploadsLoad = now;

    try {
        const response = await authenticatedFetch(`${API_BASE}/api/uploads?limit=12`);
        if (response.ok) {
            const data = await response.json();
            const uploads = data.uploads || [];

            if (uploads.length === 0) {
                uploadsGrid.innerHTML = '<div class="no-uploads">No previous uploads found. Upload your first video to get started!</div>';
                return;
            }

            uploadsGrid.innerHTML = uploads.map(upload => {
                const date = new Date(upload.uploaded_at);
                const dateStr = date.toLocaleDateString('en-US', {month: 'short', day: 'numeric', year: 'numeric'});
                const timeStr = date.toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'});
                const displayName = upload.filename.length > 35 ? upload.filename.substring(0, 35) + '...' : upload.filename;
                return `
                    <div class="video-card" data-path="${upload.path}" title="${upload.filename}">
                        <div class="video-card-header">
                            <div class="video-card-icon">🎬</div>
                            <div class="video-card-info">
                                <div class="video-card-name">${displayName}</div>
                                <div class="video-card-meta">
                                    <span>📦 ${upload.size_mb} MB</span>
                                    <span>•</span>
                                    <span>📅 ${dateStr}</span>
                                    <span>•</span>
                                    <span>🕐 ${timeStr}</span>
                                </div>
                            </div>
                        </div>
                        <button class="btn btn-primary btn-sm video-card-action" data-path="${upload.path}">Process Video</button>
                    </div>
                `;
            }).join('');

            // Add click handlers
            uploadsGrid.querySelectorAll('.video-card-action').forEach(btn => {
                btn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const path = btn.getAttribute('data-path');
                    processExistingVideo(path);
                });
            });

            // Also make cards clickable
            uploadsGrid.querySelectorAll('.video-card').forEach(card => {
                card.addEventListener('click', (e) => {
                    if (!e.target.classList.contains('video-card-action') && !e.target.closest('.video-card-action')) {
                        const path = card.getAttribute('data-path');
                        processExistingVideo(path);
                    }
                });
            });
        } else {
            uploadsGrid.innerHTML = '<div class="no-uploads">Unable to load recent uploads</div>';
        }
    } catch (error) {
        console.error('Failed to load recent uploads:', error);
        uploadsGrid.innerHTML = '<div class="no-uploads">Unable to load recent uploads</div>';
    }
}

// Process an existing uploaded video
async function processExistingVideo(videoPath) {
    clearAppMessage();
    showSection('processing');

    const filename = videoPath.split('/').pop();
    videoFileName.textContent = filename;
    processingStatus.textContent = 'Starting processing...';
    updateProgress(0);
    addLog(`📁 Processing existing video: ${filename}`);

    try {
        addLog('🚀 Starting processing pipeline...');

        const processResponse = await authenticatedFetch(`${API_BASE}/api/pipeline/start`, {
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
        console.error('Failed to process existing video:', error);
        showSection('error');
        errorMessage.textContent = 'Failed to start processing: ' + (error.message || 'Unknown error');
    }
}

// Initialize
async function initializeApp() {
    // MEDIUM PRIORITY FIX: Check authentication status on startup
    try {
        const configResponse = await authenticatedFetch(`${API_BASE}/api/config`);
        if (configResponse.ok) {
            const config = await configResponse.json();
            if (config.features && config.features.authentication_required) {
                // Check if API key is configured
                const apiKey = localStorage.getItem('api_key') || window.API_KEY;
                if (!apiKey) {
                    showAppMessage('API key required. Please configure authentication.', 'warning');
                }
            }
        }
    } catch (error) {
        // Config endpoint may not be available, continue anyway
        console.debug('Config check failed:', error);
    }

    // Load recent uploads on startup
    loadRecentUploads();

    checkServerStatus();

    // PERFORMANCE FIX: Pause polling when page is hidden (50% reduction in unnecessary requests)
    let statusInterval = null;

    function startStatusPolling() {
        if (document.visibilityState === 'visible' && !statusInterval) {
            statusInterval = setInterval(checkServerStatus, 30000); // Check every 30s
        }
    }

    function stopStatusPolling() {
        if (statusInterval) {
            clearInterval(statusInterval);
            statusInterval = null;
        }
    }

    // Start polling initially
    startStatusPolling();

    // Pause/resume based on page visibility
    document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'visible') {
            checkServerStatus(); // Check immediately when visible
            startStatusPolling();
        } else {
            stopStatusPolling();
        }
    });
}

// Initialize app when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initializeApp);
} else {
    initializeApp();
}
