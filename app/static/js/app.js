const API_BASE = '/api';

let currentFile = null;
let historyPage = 1;
let mediaStream = null;

const elements = {
    uploadArea: document.getElementById('uploadArea'),
    fileInput: document.getElementById('fileInput'),
    selectFileBtn: document.getElementById('selectFileBtn'),
    previewArea: document.getElementById('previewArea'),
    previewImage: document.getElementById('previewImage'),
    classifyBtn: document.getElementById('classifyBtn'),
    resetUploadBtn: document.getElementById('resetUploadBtn'),
    resultArea: document.getElementById('resultArea'),
    resultCard: document.getElementById('resultCard'),
    newUploadBtn: document.getElementById('newUploadBtn'),
    cameraVideo: document.getElementById('cameraVideo'),
    cameraCanvas: document.getElementById('cameraCanvas'),
    cameraOverlay: document.getElementById('cameraOverlay'),
    startCameraBtn: document.getElementById('startCameraBtn'),
    captureBtn: document.getElementById('captureBtn'),
    stopCameraBtn: document.getElementById('stopCameraBtn'),
    cameraResult: document.getElementById('cameraResult'),
    cameraResultCard: document.getElementById('cameraResultCard'),
    historyList: document.getElementById('historyList'),
    statsSummary: document.getElementById('statsSummary'),
    pagination: document.getElementById('pagination'),
    classCards: document.getElementById('classCards'),
    loadingModal: document.getElementById('loadingModal'),
    toast: document.getElementById('toast')
};

const navBtns = document.querySelectorAll('.nav-btn');
const tabContents = document.querySelectorAll('.tab-content');

function showToast(message, type = 'info') {
    elements.toast.textContent = message;
    elements.toast.className = `toast ${type}`;
    elements.toast.classList.add('show');
    
    setTimeout(() => {
        elements.toast.classList.remove('show');
    }, 3000);
}

function showLoading(show = true) {
    elements.loadingModal.style.display = show ? 'flex' : 'none';
}

function formatDate(dateStr) {
    const date = new Date(dateStr);
    return date.toLocaleString('zh-CN', {
        year: 'numeric',
        month: '2-digit',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit'
    });
}

navBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        const tabId = btn.dataset.tab;
        
        navBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        
        tabContents.forEach(tab => tab.classList.remove('active'));
        document.getElementById(`${tabId}-tab`).classList.add('active');
        
        if (tabId === 'history') {
            loadHistory();
            loadStats();
        } else if (tabId === 'guide') {
            loadClassGuide();
        }
    });
});

elements.selectFileBtn.addEventListener('click', () => {
    elements.fileInput.click();
});

elements.uploadArea.addEventListener('click', (e) => {
    if (e.target !== elements.selectFileBtn) {
        elements.fileInput.click();
    }
});

elements.uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.uploadArea.classList.add('dragover');
});

elements.uploadArea.addEventListener('dragleave', () => {
    elements.uploadArea.classList.remove('dragover');
});

elements.uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    elements.uploadArea.classList.remove('dragover');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelect(files[0]);
    }
});

elements.fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

function handleFileSelect(file) {
    const allowedTypes = ['image/jpeg', 'image/png', 'image/gif', 'image/bmp', 'image/webp'];
    
    if (!allowedTypes.includes(file.type)) {
        showToast('请选择有效的图片文件', 'error');
        return;
    }
    
    if (file.size > 16 * 1024 * 1024) {
        showToast('文件大小不能超过16MB', 'error');
        return;
    }
    
    currentFile = file;
    
    const reader = new FileReader();
    reader.onload = (e) => {
        elements.previewImage.src = e.target.result;
        elements.uploadArea.style.display = 'none';
        elements.previewArea.style.display = 'block';
        elements.resultArea.style.display = 'none';
    };
    reader.readAsDataURL(file);
}

elements.resetUploadBtn.addEventListener('click', () => {
    resetUpload();
});

elements.newUploadBtn.addEventListener('click', () => {
    resetUpload();
});

function resetUpload() {
    currentFile = null;
    elements.fileInput.value = '';
    elements.uploadArea.style.display = 'block';
    elements.previewArea.style.display = 'none';
    elements.resultArea.style.display = 'none';
}

elements.classifyBtn.addEventListener('click', async () => {
    if (!currentFile) {
        showToast('请先选择图片', 'error');
        return;
    }
    
    showLoading(true);
    
    const formData = new FormData();
    formData.append('image', currentFile);
    
    try {
        const response = await fetch(`${API_BASE}/classify`, {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayResult(result.data, elements.resultCard);
            elements.resultArea.style.display = 'block';
            showToast('识别成功！', 'success');
        } else {
            showToast(result.error || '识别失败', 'error');
        }
    } catch (error) {
        console.error('Classification error:', error);
        showToast('网络错误，请稍后重试', 'error');
    } finally {
        showLoading(false);
    }
});

function displayResult(data, container) {
    const isLowConfidence = data.confidence < 0.7;
    const confidenceClass = isLowConfidence ? 'confidence-low' : '';
    
    let examplesHtml = '';
    if (data.guide && data.guide.examples) {
        examplesHtml = data.guide.examples.map(ex => 
            `<span class="example-tag">${ex}</span>`
        ).join('');
    }
    
    const html = `
        <div class="class-header">
            <div class="class-icon" style="color: ${data.class_info.color}">${data.class_info.icon}</div>
            <div class="class-name" style="color: ${data.class_info.color}">${data.class_name}</div>
            <div class="confidence-badge ${confidenceClass}">
                置信度 ${(data.confidence * 100).toFixed(1)}%
            </div>
        </div>
        
        ${data.guide ? `
        <div class="guide-section">
            <h4>📋 类别说明</h4>
            <p class="guide-description">${data.guide.description || ''}</p>
            
            ${data.guide.examples ? `
            <h4>📦 常见物品</h4>
            <div class="guide-examples">
                ${examplesHtml}
            </div>
            ` : ''}
            
            ${data.guide.tips ? `
            <h4>💡 投放指引</h4>
            <div class="guide-tips">${data.guide.tips}</div>
            ` : ''}
        </div>
        ` : ''}
        
        <div style="margin-top: 20px; padding-top: 15px; border-top: 1px solid var(--border-color); color: var(--text-light); font-size: 0.9rem;">
            处理时间：${data.processing_time} 秒
        </div>
    `;
    
    container.innerHTML = html;
}

elements.startCameraBtn.addEventListener('click', async () => {
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'environment' },
            audio: false
        });
        
        elements.cameraVideo.srcObject = mediaStream;
        elements.cameraOverlay.classList.add('hidden');
        elements.startCameraBtn.style.display = 'none';
        elements.captureBtn.style.display = 'inline-block';
        elements.stopCameraBtn.style.display = 'inline-block';
        elements.cameraResult.style.display = 'none';
        
        showToast('摄像头已开启', 'success');
    } catch (error) {
        console.error('Camera error:', error);
        showToast('无法访问摄像头，请检查权限设置', 'error');
    }
});

elements.stopCameraBtn.addEventListener('click', () => {
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }
    
    elements.cameraVideo.srcObject = null;
    elements.cameraOverlay.classList.remove('hidden');
    elements.startCameraBtn.style.display = 'inline-block';
    elements.captureBtn.style.display = 'none';
    elements.stopCameraBtn.style.display = 'none';
    
    showToast('摄像头已关闭', 'info');
});

elements.captureBtn.addEventListener('click', async () => {
    const video = elements.cameraVideo;
    const canvas = elements.cameraCanvas;
    const context = canvas.getContext('2d');
    
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    context.drawImage(video, 0, 0);
    
    const base64Image = canvas.toDataURL('image/jpeg', 0.8);
    
    showLoading(true);
    
    try {
        const response = await fetch(`${API_BASE}/classify/base64`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image: base64Image })
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayResult(result.data, elements.cameraResultCard);
            elements.cameraResult.style.display = 'block';
            showToast('识别成功！', 'success');
        } else {
            showToast(result.error || '识别失败', 'error');
        }
    } catch (error) {
        console.error('Camera classification error:', error);
        showToast('网络错误，请稍后重试', 'error');
    } finally {
        showLoading(false);
    }
});

async function loadHistory() {
    try {
        const response = await fetch(`${API_BASE}/history?page=${historyPage}&per_page=8`);
        const result = await response.json();
        
        if (result.success) {
            displayHistory(result.data.records);
            displayPagination(result.data.stats);
        }
    } catch (error) {
        console.error('Load history error:', error);
        elements.historyList.innerHTML = '<p class="loading">加载失败，请稍后重试</p>';
    }
}

function displayHistory(records) {
    if (records.length === 0) {
        elements.historyList.innerHTML = `
            <div class="empty-state">
                <div class="empty-state-icon">📭</div>
                <p class="empty-state-text">暂无识别记录</p>
            </div>
        `;
        elements.pagination.style.display = 'none';
        return;
    }
    
    const html = `
        <div class="history-grid">
            ${records.map(record => `
                <div class="history-item" data-id="${record.id}">
                    <img src="${record.image_url}" alt="识别图片" class="history-image">
                    <div class="history-info">
                        <div class="history-class">
                            <span>${getClassIcon(record.predicted_class)}</span>
                            ${record.predicted_class}
                        </div>
                        <div class="history-confidence">置信度：${record.confidence}%</div>
                        <div class="history-time">${formatDate(record.created_at)}</div>
                    </div>
                </div>
            `).join('')}
        </div>
    `;
    
    elements.historyList.innerHTML = html;
}

function displayPagination(stats) {
    if (stats.pages <= 1) {
        elements.pagination.style.display = 'none';
        return;
    }
    
    let pagesHtml = '';
    
    for (let i = 1; i <= stats.pages; i++) {
        const isActive = i === stats.current_page;
        pagesHtml += `<button class="page-btn ${isActive ? 'active' : ''}" data-page="${i}">${i}</button>`;
    }
    
    const html = `
        <button class="page-btn" data-page="${stats.current_page - 1}" ${!stats.has_prev ? 'disabled' : ''}>上一页</button>
        ${pagesHtml}
        <button class="page-btn" data-page="${stats.current_page + 1}" ${!stats.has_next ? 'disabled' : ''}>下一页</button>
    `;
    
    elements.pagination.innerHTML = html;
    elements.pagination.style.display = 'flex';
    
    elements.pagination.querySelectorAll('.page-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            if (!btn.disabled) {
                historyPage = parseInt(btn.dataset.page);
                loadHistory();
            }
        });
    });
}

function getClassIcon(className) {
    const icons = {
        '可回收物': '♻️',
        '有害垃圾': '☠️',
        '厨余垃圾': '🍎',
        '其他垃圾': '🗑️'
    };
    return icons[className] || '📦';
}

async function loadStats() {
    try {
        const response = await fetch(`${API_BASE}/stats`);
        const result = await response.json();
        
        if (result.success) {
            const data = result.data;
            elements.statsSummary.innerHTML = `
                <div class="stat-item">
                    <div class="stat-value">${data.total_records}</div>
                    <div class="stat-label">总识别次数</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">${data.recent_24h}</div>
                    <div class="stat-label">今日识别</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">${data.average_confidence}%</div>
                    <div class="stat-label">平均置信度</div>
                </div>
            `;
        }
    } catch (error) {
        console.error('Load stats error:', error);
    }
}

async function loadClassGuide() {
    try {
        const response = await fetch(`${API_BASE}/classes`);
        const result = await response.json();
        
        if (result.success) {
            displayClassGuide(result.data);
        }
    } catch (error) {
        console.error('Load class guide error:', error);
    }
}

function displayClassGuide(classes) {
    const html = classes.map(cls => {
        let examplesHtml = '';
        if (cls.guide && cls.guide.examples) {
            examplesHtml = cls.guide.examples.map(ex => 
                `<span class="example-tag">${ex}</span>`
            ).join('');
        }
        
        return `
            <div class="class-card" style="border-left-color: ${cls.color}">
                <div class="class-card-header">
                    <div class="class-card-icon">${cls.icon}</div>
                    <div class="class-card-name" style="color: ${cls.color}">${cls.name}</div>
                </div>
                <p class="class-card-description">${cls.guide.description || ''}</p>
                ${cls.guide.examples ? `
                <div class="class-card-examples">
                    ${examplesHtml}
                </div>
                ` : ''}
                ${cls.guide.tips ? `
                <div class="class-card-tips">
                    <strong>投放指引：</strong>${cls.guide.tips}
                </div>
                ` : ''}
            </div>
        `;
    }).join('');
    
    elements.classCards.innerHTML = html;
}

document.addEventListener('DOMContentLoaded', () => {
    loadClassGuide();
});
