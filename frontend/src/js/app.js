/**
 * Frontend Application Logic
 * Handles all interactions with the Python API
 * Enhanced with glassmorphism UI, smooth animations, and better feedback
 */

// API URL configuration for remote access
// Priority: 1) URL parameter ?api=  2) localStorage  3) Auto-detect from hostname
function getApiUrl() {
    // Check URL parameter first (e.g., ?api=https://your-ngrok-url.ngrok.io)
    const urlParams = new URLSearchParams(window.location.search);
    const apiParam = urlParams.get('api');
    if (apiParam) {
        localStorage.setItem('API_URL', apiParam);
        return apiParam;
    }

    // Check localStorage for saved API URL
    const savedUrl = localStorage.getItem('API_URL');
    if (savedUrl) {
        return savedUrl;
    }

    // Handle Electron 'file://' protocol or missing hostname
    if (window.location.protocol === 'file:' || !window.location.hostname) {
        return 'http://localhost:8000';
    }

    // Auto-detect based on current hostname
    if (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1') {
        return 'http://127.0.0.1:8000';
    }

    // Use same host as frontend with port 8000
    return `http://${window.location.hostname}:8000`;
}

let API_URL = getApiUrl();
console.log('API URL:', API_URL);
let allDocuments = []; // Store all documents for filtering
let currentFilter = 'all'; // Current active filter
let queryImageFile = null;

// SVG Icons for dynamic content
const ICONS = {
    document: `<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="2" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m2.25 0H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z" /></svg>`,
    text: `<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="2" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z" /></svg>`,
    image: `<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="2" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="m2.25 15.75 5.159-5.159a2.25 2.25 0 0 1 3.182 0l5.159 5.159m-1.5-1.5 1.409-1.409a2.25 2.25 0 0 1 3.182 0l2.909 2.909m-18 3.75h16.5a1.5 1.5 0 0 0 1.5-1.5V6a1.5 1.5 0 0 0-1.5-1.5H3.75A1.5 1.5 0 0 0 2.25 6v12a1.5 1.5 0 0 0 1.5 1.5Zm10.5-11.25h.008v.008h-.008V8.25Zm.375 0a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Z" /></svg>`,
    video: `<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="2" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="m15.75 10.5 4.72-4.72a.75.75 0 0 1 1.28.53v11.38a.75.75 0 0 1-1.28.53l-4.72-4.72M4.5 18.75h9a2.25 2.25 0 0 0 2.25-2.25v-9a2.25 2.25 0 0 0-2.25-2.25h-9A2.25 2.25 0 0 0 2.25 7.5v9a2.25 2.25 0 0 0 2.25 2.25Z" /></svg>`,
    play: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><path fill-rule="evenodd" d="M4.5 5.653c0-1.427 1.529-2.33 2.779-1.643l11.54 6.347c1.295.712 1.295 2.573 0 3.286L7.28 19.99c-1.25.687-2.779-.217-2.779-1.643V5.653Z" clip-rule="evenodd" /></svg>`,
    success: `<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="2" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75 11.25 15 15 9.75M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0Z" /></svg>`,
    error: `<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="2" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m9-.75a9 9 0 1 1-18 0 9 9 0 0 1 18 0Zm-9 3.75h.008v.008H12v-.008Z" /></svg>`,
    info: `<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="2" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="m11.25 11.25.041-.02a.75.75 0 0 1 1.063.852l-.708 2.836a.75.75 0 0 0 1.063.853l.041-.021M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0Zm-9-3.75h.008v.008H12V8.25Z" /></svg>`,
    warning: `<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="2" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126ZM12 15.75h.007v.008H12v-.008Z" /></svg>`,
    star: `<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="2" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M11.48 3.499a.562.562 0 0 1 1.04 0l2.125 5.111a.563.563 0 0 0 .475.345l5.518.442c.499.04.701.663.321.988l-4.204 3.602a.563.563 0 0 0-.182.557l1.285 5.385a.562.562 0 0 1-.84.61l-4.725-2.885a.562.562 0 0 0-.586 0L6.982 20.54a.562.562 0 0 1-.84-.61l1.285-5.386a.562.562 0 0 0-.182-.557l-4.204-3.602a.562.562 0 0 1 .321-.988l5.518-.442a.563.563 0 0 0 .475-.345L11.48 3.5Z" /></svg>`,
    hash: `<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="2" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" d="M5.25 8.25h15m-16.5 7.5h15m-1.8-13.5-3.9 19.5m-2.1-19.5-3.9 19.5" /></svg>`
};

// Initialize app when DOM is loaded
document.addEventListener('DOMContentLoaded', async () => {
    console.log('App initializing...');

    // Get API URL from Electron if available
    if (window.electronAPI) {
        API_URL = await window.electronAPI.getApiUrl();
        console.log('API URL:', API_URL);
    }

    // Check API status
    await checkAPIStatus();

    // Setup drag and drop
    setupDragAndDrop();

    // Refresh documents list
    await refreshDocumentsList();

    // Setup auto-refresh
    setInterval(checkAPIStatus, 10000);

    // Add entrance animations
    animateOnLoad();
});

/**
 * Add entrance animations to elements
 */
function animateOnLoad() {
    const sidebar = document.querySelector('.sidebar');
    const mainContent = document.querySelector('.main-content');

    if (sidebar) sidebar.classList.add('animate-fade-in');
    if (mainContent) mainContent.classList.add('animate-slide-up');
}

/**
 * Check API status and update UI
 */
async function checkAPIStatus() {
    try {
        const response = await fetch(`${API_URL}/health`);
        const data = await response.json();

        if (data.status === 'ready') {
            updateStatus('ready', 'Ready');
            document.getElementById('docCount').textContent = data.num_documents;
            document.getElementById('rerankerStatus').textContent = data.has_reranker ? 'Enabled' : 'Disabled';
            document.getElementById('deviceInfo').textContent = data.device;
        } else {
            updateStatus('loading', 'Not Initialized');
        }
    } catch (error) {
        console.error('Status check failed:', error);
        updateStatus('error', 'API Error');
    }
}

/**
 * Update status indicator
 */
function updateStatus(status, text) {
    const indicator = document.getElementById('statusIndicator');
    const statusText = document.getElementById('statusText');

    indicator.className = `status-indicator ${status}`;
    statusText.textContent = text;
}

/**
 * Setup drag and drop for file upload areas
 */
function setupDragAndDrop() {
    const fileDropZone = document.getElementById('fileDropZone');

    if (fileDropZone) {
        setupDropZone(fileDropZone, handleFileDrop, selectFileDocument);
    }
}

function setupDropZone(element, dropHandler, clickHandler) {
    element.addEventListener('dragover', (e) => {
        e.preventDefault();
        element.classList.add('dragover');
    });

    element.addEventListener('dragleave', () => {
        element.classList.remove('dragover');
    });

    element.addEventListener('drop', (e) => {
        e.preventDefault();
        element.classList.remove('dragover');
        dropHandler(e.dataTransfer.files);
    });

    // Make entire drop zone clickable
    element.addEventListener('click', (e) => {
        if (e.target.tagName !== 'BUTTON') {
            clickHandler();
        }
    });
}

/**
 * Add text document
 */
async function addTextDocument() {
    const textInput = document.getElementById('textInput');
    const text = textInput.value.trim();

    if (!text) {
        showToast('Please enter some text', 'error');
        return;
    }

    showLoading('Adding text document...', 'Processing your content');

    try {
        const response = await fetch(`${API_URL}/v1/documents`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify([{
                id: crypto.randomUUID(),
                text: text,
                metadata: { source: 'user_input' }
            }])
        });

        const data = await response.json();

        if (response.ok) {
            showToast(`Document added successfully`, 'success');
            textInput.value = '';
            await refreshDocumentsList();
            await checkAPIStatus();
        } else {
            throw new Error(data.detail || 'Failed to add document');
        }
    } catch (error) {
        console.error('Error adding text document:', error);
        showToast(`Error: ${error.message}`, 'error');
    } finally {
        hideLoading();
    }
}

/**
 * Select and upload image file
 */
function selectImageFile() {
    document.getElementById('imageInput').click();
}

async function uploadImageFile() {
    const input = document.getElementById('imageInput');
    if (input.files.length > 0) {
        await handleImageDrop(input.files);
        input.value = '';
    }
}

/**
 * Handle image drop/upload
 */
async function handleImageDrop(files) {
    if (files.length === 0) return;

    const file = files[0];

    if (!file.type.startsWith('image/')) {
        showToast('Please select an image file', 'error');
        return;
    }

    showLoading(`Uploading ${file.name}...`, 'Processing image');

    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch(`${API_URL}/v1/ingest/file`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            showToast('Image added successfully', 'success');
            await refreshDocumentsList();
            await checkAPIStatus();
        } else {
            throw new Error(data.detail || 'Failed to add image');
        }
    } catch (error) {
        console.error('Error uploading image:', error);
        showToast(`Error: ${error.message}`, 'error');
    } finally {
        hideLoading();
    }
}

/**
 * Select and upload file (image, video, or text)
 */
function selectFileDocument() {
    document.getElementById('fileInput').click();
}

async function uploadFileDocument() {
    const input = document.getElementById('fileInput');
    if (input.files.length > 0) {
        await handleFileDrop(input.files);
        input.value = '';
    }
}

function getFileExtension(fileName) {
    const parts = fileName.split('.');
    return parts.length > 1 ? `.${parts.pop().toLowerCase()}` : '';
}

/**
 * Handle file drop/upload
 */
async function handleFileDrop(files) {
    if (files.length === 0) return;

    const file = files[0];
    const blockedExts = ['.pdf', '.xlsx', '.xls'];
    const textExts = ['.txt', '.md'];
    const videoExts = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.wmv', '.flv'];
    const fileExt = getFileExtension(file.name);

    if (blockedExts.includes(fileExt)) {
        showToast('PDF/XLSX files are not supported', 'error');
        return;
    }

    const isImage = file.type.startsWith('image/');
    const isVideo = file.type.startsWith('video/') || videoExts.includes(fileExt);
    const isText = textExts.includes(fileExt);

    if (!isImage && !isVideo && !isText) {
        showToast('Unsupported file. Use image, video, or text (.txt, .md).', 'error');
        return;
    }

    showLoading(`Uploading ${file.name}...`, 'Processing file for embedding');

    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch(`${API_URL}/v1/ingest/file`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            showToast('File added successfully', 'success');
            await refreshDocumentsList();
            await checkAPIStatus();
        } else {
            throw new Error(data.detail || 'Failed to add file');
        }
    } catch (error) {
        console.error('Error uploading file:', error);
        showToast(`Error: ${error.message}`, 'error');
    } finally {
        hideLoading();
    }
}

/**
 * Perform query
 */
async function performQuery() {
    const queryInput = document.getElementById('queryInput');
    const query = queryInput.value.trim();

    if (!query && !queryImageFile) {
        showToast('Please enter text, upload an image, or both', 'error');
        return;
    }

    const useReranker = document.getElementById('useReranker').checked;
    const k = parseInt(document.getElementById('numResults').value);
    const instruction = document.getElementById('instructionInput').value.trim();

    // Show skeleton loading in results container
    showResultsSkeleton(k);
    showLoading('Searching...', 'Finding relevant documents');

    try {
        const formData = new FormData();
        formData.append('k', k.toString());
        formData.append('use_reranker', useReranker.toString());
        if (query) formData.append('query', query);
        if (instruction) formData.append('instruction', instruction);
        if (queryImageFile) formData.append('image', queryImageFile);

        const response = await fetch(`${API_URL}/v1/query`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            displayResults(data);
            showToast(`Found ${data.num_results} results`, 'success');
        } else {
            throw new Error(data.detail || 'Query failed');
        }
    } catch (error) {
        console.error('Query error:', error);
        showToast(`Error: ${error.message}`, 'error');
        clearResultsSkeleton();
    } finally {
        hideLoading();
    }
}

/**
 * Handle Enter key in query input
 */
function handleQueryKeyPress(event) {
    if (event.key === 'Enter') {
        performQuery();
    }
}

function selectQueryImage() {
    document.getElementById('queryImageInput').click();
}

function handleQueryImageChange() {
    const input = document.getElementById('queryImageInput');
    const preview = document.getElementById('queryImagePreview');
    const clearBtn = document.getElementById('clearQueryImageBtn');
    const file = input.files && input.files[0] ? input.files[0] : null;

    if (!file) {
        clearQueryImage();
        return;
    }

    if (!file.type.startsWith('image/')) {
        showToast('Please select an image file', 'error');
        input.value = '';
        return;
    }

    queryImageFile = file;
    preview.innerHTML = `<img src="${URL.createObjectURL(file)}" alt="Query preview">`;
    preview.classList.remove('is-hidden');
    clearBtn.style.display = 'inline-flex';
}

function clearQueryImage() {
    const input = document.getElementById('queryImageInput');
    const preview = document.getElementById('queryImagePreview');
    const clearBtn = document.getElementById('clearQueryImageBtn');

    queryImageFile = null;
    input.value = '';
    preview.innerHTML = '';
    preview.classList.add('is-hidden');
    clearBtn.style.display = 'none';
}

/**
 * Show skeleton loading for results
 */
function showResultsSkeleton(count) {
    const container = document.getElementById('resultsContainer');
    let skeletons = '';

    for (let i = 0; i < count; i++) {
        skeletons += `
            <div class="skeleton-card stagger-item">
                <div class="skeleton skeleton-text" style="width: 30%; height: 24px;"></div>
                <div class="skeleton skeleton-text" style="width: 100%; margin-top: 1rem;"></div>
                <div class="skeleton skeleton-text" style="width: 90%;"></div>
                <div class="skeleton skeleton-text" style="width: 60%;"></div>
            </div>
        `;
    }

    container.innerHTML = skeletons;
}

/**
 * Clear skeleton loading
 */
function clearResultsSkeleton() {
    const container = document.getElementById('resultsContainer');
    container.innerHTML = `
        <div class="empty-state">
            <svg class="empty-state-icon" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor">
                <path stroke-linecap="round" stroke-linejoin="round" d="m21 21-5.197-5.197m0 0A7.5 7.5 0 1 0 5.196 5.196a7.5 7.5 0 0 0 10.607 10.607Z" />
            </svg>
            <h3>No results yet</h3>
            <p>Add documents using the sidebar, then search to find relevant content.</p>
        </div>
    `;
}

/**
 * Display query results
 */
function displayResults(data) {
    const container = document.getElementById('resultsContainer');
    const countEl = document.getElementById('resultsCount');

    if (data.num_results === 0) {
        container.innerHTML = `
            <div class="empty-state animate-fade-in">
                <svg class="empty-state-icon" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor">
                    <path stroke-linecap="round" stroke-linejoin="round" d="m21 21-5.197-5.197m0 0A7.5 7.5 0 1 0 5.196 5.196a7.5 7.5 0 0 0 10.607 10.607Z" />
                </svg>
                <h3>No results found</h3>
                <p>Try adjusting your query or add more documents.</p>
            </div>
        `;
        countEl.textContent = '';
        return;
    }

    countEl.innerHTML = `${data.num_results} result${data.num_results !== 1 ? 's' : ''} | Reranker: ${data.reranker_used ? 'Yes' : 'No'}`;

    container.innerHTML = data.results.map((result, index) => `
        <div class="result-card stagger-item" style="animation-delay: ${index * 0.05}s;">
            <div class="result-header">
                <div class="result-rank">
                    ${ICONS.star}
                    Rank #${result.rank}
                </div>
                <div class="result-score">
                    ${ICONS.hash}
                    Score: ${result.score.toFixed(4)}
                </div>
            </div>
            <div class="result-content">
                ${result.image_url ? `<img src="${API_URL}${result.image_url}" alt="Result Image" class="result-image">` : ''}
                ${result.video_url ? `
                    <div class="video-thumbnail-wrapper" onclick="openVideoPreview('${API_URL}${result.video_url}', '${escapeHtml(result.text || 'Video')}')">
                        <video src="${API_URL}${result.video_url}" class="result-video-thumbnail" preload="metadata"></video>
                        <div class="video-play-overlay">
                            ${ICONS.play}
                        </div>
                    </div>
                ` : ''}
                <p>${escapeHtml(result.text) || '<em style="color: var(--text-muted);">No text content</em>'}</p>
            </div>
            <div class="result-meta">
                <div class="result-meta-item">
                    ${ICONS.document}
                    ID: <strong>${result.document_id}</strong>
                </div>
                ${result.has_image ? `<div class="result-meta-item">${ICONS.image} Has Image</div>` : ''}
                ${result.has_video ? `<div class="result-meta-item">${ICONS.video} Has Video</div>` : ''}
                ${Object.keys(result.metadata).length > 0 ? `
                    <div class="result-meta-item">
                        ${ICONS.info}
                        ${escapeHtml(JSON.stringify(result.metadata))}
                    </div>
                ` : ''}
            </div>
        </div>
    `).join('');
}

/**
 * Refresh documents list
 */
async function refreshDocumentsList() {
    const container = document.getElementById('documentsContainer');

    // Show skeleton loading
    container.innerHTML = `
        <div class="skeleton-card">
            <div class="skeleton skeleton-text" style="width: 50%;"></div>
            <div class="skeleton skeleton-text" style="width: 100%;"></div>
            <div class="skeleton skeleton-text" style="width: 40%;"></div>
        </div>
        <div class="skeleton-card">
            <div class="skeleton skeleton-text" style="width: 50%;"></div>
            <div class="skeleton skeleton-text" style="width: 100%;"></div>
            <div class="skeleton skeleton-text" style="width: 40%;"></div>
        </div>
    `;

    try {
        const response = await fetch(`${API_URL}/v1/documents`);
        const data = await response.json();

        // Store documents globally for filtering
        allDocuments = data.documents || [];

        // Update tab counts
        updateTabCounts();

        // Render documents with current filter
        renderDocuments();

    } catch (error) {
        console.error('Error refreshing documents:', error);
        container.innerHTML = `
            <div class="empty-state animate-fade-in">
                <svg class="empty-state-icon" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor">
                    <path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m9-.75a9 9 0 1 1-18 0 9 9 0 0 1 18 0Zm-9 3.75h.008v.008H12v-.008Z" />
                </svg>
                <h3>Failed to load documents</h3>
                <p>Please check your connection and try again.</p>
            </div>
        `;
    }
}

/**
 * Update tab counts
 */
function updateTabCounts() {
    const counts = {
        all: allDocuments.length,
        text: 0,
        image: 0,
        video: 0
    };

    allDocuments.forEach(doc => {
        const type = getDocumentCategory(doc.type);
        if (counts[type] !== undefined) {
            counts[type]++;
        }
    });

    // Update count badges
    const countAll = document.getElementById('countAll');
    const countText = document.getElementById('countText');
    const countImage = document.getElementById('countImage');
    const countVideo = document.getElementById('countVideo');

    if (countAll) countAll.textContent = counts.all;
    if (countText) countText.textContent = counts.text;
    if (countImage) countImage.textContent = counts.image;
    if (countVideo) countVideo.textContent = counts.video;
}

/**
 * Get document category for filtering
 */
function getDocumentCategory(type) {
    if (type === 'video') return 'video';
    if (type === 'image' || type === 'pdf_page') return 'image';
    return 'text';
}

/**
 * Filter documents by type
 */
function filterDocuments(filter) {
    currentFilter = filter;

    // Update active tab
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.filter === filter);
    });

    // Re-render documents
    renderDocuments();
}

/**
 * Render documents based on current filter
 */
function renderDocuments() {
    const container = document.getElementById('documentsContainer');

    // Filter documents
    const filteredDocs = currentFilter === 'all'
        ? allDocuments
        : allDocuments.filter(doc => getDocumentCategory(doc.type) === currentFilter);

    if (filteredDocs.length === 0) {
        const emptyMessage = currentFilter === 'all'
            ? { title: 'No documents indexed', desc: 'Upload text, images, or videos to get started.' }
            : { title: `No ${currentFilter} documents`, desc: `Upload ${currentFilter} files to see them here.` };

        container.innerHTML = `
            <div class="empty-state animate-fade-in">
                <svg class="empty-state-icon" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor">
                    <path stroke-linecap="round" stroke-linejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m2.25 0H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z" />
                </svg>
                <h3>${emptyMessage.title}</h3>
                <p>${emptyMessage.desc}</p>
            </div>
        `;
        return;
    }

    container.innerHTML = filteredDocs.map((doc, index) => `
        <div class="document-card stagger-item" data-type="${getDocumentCategory(doc.type)}" style="animation-delay: ${index * 0.05}s;">
            <div class="document-header">
                <span class="document-type-icon ${doc.type}">
                    ${doc.type === 'video' ? ICONS.video : doc.type === 'image' || doc.type === 'pdf_page' ? ICONS.image : ICONS.text}
                </span>
                <div class="document-info">
                    <div class="document-filename" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</div>
                    <div class="document-type-label">${doc.type === 'pdf_page' ? 'PDF Page' : doc.type.charAt(0).toUpperCase() + doc.type.slice(1)}</div>
                </div>
            </div>
            ${doc.image_url ? `
                <div class="document-media">
                    <img src="${API_URL}${doc.image_url}" alt="${escapeHtml(doc.filename)}" class="document-image" loading="lazy">
                </div>
            ` : ''}
            ${doc.video_url ? `
                <div class="document-media">
                    <div class="video-thumbnail-wrapper" onclick="openVideoPreview('${API_URL}${doc.video_url}', '${escapeHtml(doc.filename || 'Video')}')">
                        <video src="${API_URL}${doc.video_url}" class="document-video-thumbnail" preload="metadata"></video>
                        <div class="video-play-overlay small">
                            ${ICONS.play}
                        </div>
                    </div>
                </div>
            ` : ''}
            ${doc.text_preview && !doc.image_url && !doc.video_url ? `
                <div class="document-preview">${escapeHtml(doc.text_preview)}</div>
            ` : ''}
        </div>
    `).join('');
}

/**
 * Clear all documents
 */
async function clearAllDocuments() {
    if (!confirm('Are you sure you want to clear all documents? This cannot be undone.')) {
        return;
    }

    showLoading('Clearing all documents...', 'Removing all indexed content');

    try {
        const response = await fetch(`${API_URL}/v1/clear`, {
            method: 'POST'
        });

        const data = await response.json();

        if (response.ok) {
            showToast('All documents cleared', 'success');
            await refreshDocumentsList();
            await checkAPIStatus();

            // Clear results
            clearResultsSkeleton();
            document.getElementById('resultsCount').textContent = '';
        } else {
            throw new Error(data.detail || 'Failed to clear documents');
        }
    } catch (error) {
        console.error('Error clearing documents:', error);
        showToast(`Error: ${error.message}`, 'error');
    } finally {
        hideLoading();
    }
}

/**
 * Show loading overlay with enhanced feedback
 */
function showLoading(text = 'Processing...', subtext = 'This may take a moment') {
    const overlay = document.getElementById('loadingOverlay');
    const textEl = document.getElementById('loadingText');
    const subtextEl = document.getElementById('loadingSubtext');

    textEl.textContent = text;
    subtextEl.textContent = subtext;
    overlay.classList.add('visible');
}

/**
 * Hide loading overlay
 */
function hideLoading() {
    const overlay = document.getElementById('loadingOverlay');
    overlay.classList.remove('visible');
}

/**
 * Show toast notification with icons
 */
function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;

    const iconHtml = ICONS[type] || ICONS.info;

    toast.innerHTML = `
        <span class="toast-icon">${iconHtml}</span>
        <div class="toast-content">
            <span class="toast-message">${escapeHtml(message)}</span>
        </div>
    `;

    container.appendChild(toast);

    // Auto remove after 4 seconds
    setTimeout(() => {
        toast.classList.add('hiding');
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

/**
 * Escape HTML to prevent XSS
 */
function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

/**
 * Open video preview modal
 */
function openVideoPreview(videoUrl, title) {
    const modal = document.getElementById('videoPreviewModal');
    const player = document.getElementById('videoPreviewPlayer');
    const titleEl = document.getElementById('videoPreviewTitle');

    player.src = videoUrl;
    titleEl.textContent = title || 'Video Preview';
    modal.classList.add('visible');

    // Prevent body scroll when modal is open
    document.body.style.overflow = 'hidden';
}

/**
 * Close video preview modal
 */
function closeVideoPreview() {
    const modal = document.getElementById('videoPreviewModal');
    const player = document.getElementById('videoPreviewPlayer');

    modal.classList.remove('visible');

    // Pause and reset the video
    player.pause();
    player.src = '';

    // Restore body scroll
    document.body.style.overflow = '';
}

// Close video preview on Escape key
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        const modal = document.getElementById('videoPreviewModal');
        if (modal && modal.classList.contains('visible')) {
            closeVideoPreview();
        }
    }
});

/**
 * Load sample data from server's data/ directory
 */
async function loadSampleData() {
    showLoading('Loading sample data...', 'Indexing files from data/ folder');

    try {
        const response = await fetch(`${API_URL}/v1/load-samples`, {
            method: 'POST'
        });

        const data = await response.json();

        if (response.ok) {
            showToast(`Loaded ${data.loaded} documents (${data.total_documents} total)`, 'success');
            await refreshDocumentsList();
            await checkAPIStatus();
        } else {
            throw new Error(data.detail || 'Failed to load sample data');
        }
    } catch (error) {
        console.error('Error loading sample data:', error);
        showToast(`Error: ${error.message}`, 'error');
    } finally {
        hideLoading();
    }
}

// Make functions available globally
window.addTextDocument = addTextDocument;
window.selectImageFile = selectImageFile;
window.uploadImageFile = uploadImageFile;
window.selectFileDocument = selectFileDocument;
window.uploadFileDocument = uploadFileDocument;
window.performQuery = performQuery;
window.handleQueryKeyPress = handleQueryKeyPress;
window.selectQueryImage = selectQueryImage;
window.handleQueryImageChange = handleQueryImageChange;
window.clearQueryImage = clearQueryImage;
window.clearAllDocuments = clearAllDocuments;
window.refreshDocumentsList = refreshDocumentsList;
window.filterDocuments = filterDocuments;
window.openVideoPreview = openVideoPreview;
window.closeVideoPreview = closeVideoPreview;
window.loadSampleData = loadSampleData;
