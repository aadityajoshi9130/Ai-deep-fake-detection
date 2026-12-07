/**
 * DeepGuard AI: Client Application Controller
 * Professional product UI/UX controller connecting directly to FastAPI backend.
 */

(function () {
    'use strict';

    // Base API URL configuration
    const API_BASE = (window.location.port === '8000') 
        ? '' 
        : (window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost' || window.location.protocol === 'file:')
            ? 'http://127.0.0.1:8000'
            : '';

    // =========================================================================
    // DOM Element References
    // =========================================================================
    
    // Top Navigation & Modals
    const navAnalyze = document.getElementById('navAnalyze');
    const navHowItWorks = document.getElementById('navHowItWorks');
    const navAbout = document.getElementById('navAbout');
    const navHistoryBtn = document.getElementById('navHistoryBtn');
    const navHistoryCount = document.getElementById('navHistoryCount');
    const navStartNewBtn = document.getElementById('navStartNewBtn');
    const mobileNavToggle = document.getElementById('mobileNavToggle');
    const mobileNavPanel = document.getElementById('mobileNavPanel');
    const mobileNavBackdrop = document.getElementById('mobileNavBackdrop');

    const heroCtaBtn = document.getElementById('heroCtaBtn');
    const heroHowItWorksBtn = document.getElementById('heroHowItWorksBtn');

    // Flow Steps
    const stepUpload = document.getElementById('stepUpload');
    const stepProcessing = document.getElementById('stepProcessing');
    const stepResult = document.getElementById('stepResult');
    const stepEvidence = document.getElementById('stepEvidence');
    const stepStability = document.getElementById('stepStability');
    const stepReport = document.getElementById('stepReport');
    const flowSteps = [stepUpload, stepProcessing, stepResult, stepEvidence, stepStability, stepReport];

    // Upload Elements
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const browseFilesBtn = document.getElementById('browseFilesBtn');
    const dropzoneEmpty = document.getElementById('dropzoneEmpty');
    const dropzoneSelected = document.getElementById('dropzoneSelected');
    const imagePreviewThumb = document.getElementById('imagePreviewThumb');
    const videoPreviewThumb = document.getElementById('videoPreviewThumb');
    const genericFileIcon = document.getElementById('genericFileIcon');
    const selectedFileName = document.getElementById('selectedFileName');
    const selectedFileSize = document.getElementById('selectedFileSize');
    const removeFileBtn = document.getElementById('removeFileBtn');
    const startAnalyzeBtn = document.getElementById('startAnalyzeBtn');
    const uploadErrorAlert = document.getElementById('uploadErrorAlert');
    const uploadErrorText = document.getElementById('uploadErrorText');
    const closeErrorBtn = document.getElementById('closeErrorBtn');
    const uploadSectionAnchor = document.getElementById('uploadSectionAnchor');

    // Recent Analyses Feed Elements
    const btnRefreshRecent = document.getElementById('btnRefreshRecent');
    const recentEmptyState = document.getElementById('recentEmptyState');
    const recentTable = document.getElementById('recentTable');
    const recentTableBody = document.getElementById('recentTableBody');
    const btnRefreshSystemStatus = document.getElementById('btnRefreshSystemStatus');
    const datasetStatusPanel = document.getElementById('datasetStatusPanel');
    const modelStatusPanel = document.getElementById('modelStatusPanel');

    // Processing Screen Elements
    const processingFileName = document.getElementById('processingFileName');
    const processingTypeBadge = document.getElementById('processingTypeBadge');
    const processingMediaIcon = document.getElementById('processingMediaIcon');
    const liveProgressBarFill = document.getElementById('liveProgressBarFill');
    const liveProgressMessage = document.getElementById('liveProgressMessage');
    const liveProgressPercent = document.getElementById('liveProgressPercent');
    const stagePrep = document.getElementById('stagePrep');
    const stageVisual = document.getElementById('stageVisual');
    const stageConsistency = document.getElementById('stageConsistency');
    const stageCombining = document.getElementById('stageCombining');
    const technicalStepLog = document.getElementById('technicalStepLog');

    // Result Screen Elements
    const btnBackToHomeFromResult = document.getElementById('btnBackToHomeFromResult');
    const resultTimestampText = document.getElementById('resultTimestampText');
    const resultDisplayImg = document.getElementById('resultDisplayImg');
    const resultDisplayVideo = document.getElementById('resultDisplayVideo');
    const resultFileName = document.getElementById('resultFileName');
    const resultMetaSpecs = document.getElementById('resultMetaSpecs');
    const verdictBanner = document.getElementById('verdictBanner');
    const verdictHeading = document.getElementById('verdictHeading');
    const verdictExplanation = document.getElementById('verdictExplanation');
    const verdictSvgIcon = document.getElementById('verdictSvgIcon');
    const riskScoreDisplay = document.getElementById('riskScoreDisplay');
    const riskScoreFill = document.getElementById('riskScoreFill');
    const riskScoreLabel = document.getElementById('riskScoreLabel');
    const visualEvidenceDesc = document.getElementById('visualEvidenceDesc');
    const visualEvidenceBadge = document.getElementById('visualEvidenceBadge');
    const videoConsistencyDesc = document.getElementById('videoConsistencyDesc');
    const videoConsistencyBadge = document.getElementById('videoConsistencyBadge');
    const frequencyEvidenceDesc = document.getElementById('frequencyEvidenceDesc');
    const frequencyEvidenceBadge = document.getElementById('frequencyEvidenceBadge');
    const btnViewEvidence = document.getElementById('btnViewEvidence');
    const btnRunStability = document.getElementById('btnRunStability');
    const btnOpenReport = document.getElementById('btnOpenReport');

    // Evidence Screen Elements
    const btnBackToResultFromEvidence = document.getElementById('btnBackToResultFromEvidence');
    const evidenceVisualBadge = document.getElementById('evidenceVisualBadge');
    const evidenceVisualDesc = document.getElementById('evidenceVisualDesc');
    const evidenceFaceCropImg = document.getElementById('evidenceFaceCropImg');
    const evidenceHeatmapCropImg = document.getElementById('evidenceHeatmapCropImg');
    const evidenceTemporalBadge = document.getElementById('evidenceTemporalBadge');
    const evidenceTemporalDesc = document.getElementById('evidenceTemporalDesc');
    const evidenceTimelineFrames = document.getElementById('evidenceTimelineFrames');
    const evidenceTemporalAttention = document.getElementById('evidenceTemporalAttention');
    const evidenceFrequencyBadge = document.getElementById('evidenceFrequencyBadge');
    const evidenceFrequencyDesc = document.getElementById('evidenceFrequencyDesc');
    const evidenceSpectrumCropImg = document.getElementById('evidenceSpectrumCropImg');
    const evidenceTechnicalScores = document.getElementById('evidenceTechnicalScores');
    const btnGoToStabilityFromEvidence = document.getElementById('btnGoToStabilityFromEvidence');

    // Stability Screen Elements
    const btnBackToResultFromStability = document.getElementById('btnBackToResultFromStability');
    const stabilityStatusTitle = document.getElementById('stabilityStatusTitle');
    const stabilityStatusPill = document.getElementById('stabilityStatusPill');
    const stabilityVariantsTableBody = document.getElementById('stabilityVariantsTableBody');
    const stabilityExplanationPara = document.getElementById('stabilityExplanationPara');
    const stabilityMaxDeltaVal = document.getElementById('stabilityMaxDeltaVal');
    const stabilityVarianceVal = document.getElementById('stabilityVarianceVal');
    const btnGoToReportFromStability = document.getElementById('btnGoToReportFromStability');

    // Report Screen Elements
    const btnBackToResultFromReport = document.getElementById('btnBackToResultFromReport');
    const btnPrintReportBtn = document.getElementById('btnPrintReportBtn');
    const btnDownloadJsonBtn = document.getElementById('btnDownloadJsonBtn');
    const reportJobId = document.getElementById('reportJobId');
    const reportDateText = document.getElementById('reportDateText');
    const reportFileName = document.getElementById('reportFileName');
    const reportMediaType = document.getElementById('reportMediaType');
    const reportVerdictText = document.getElementById('reportVerdictText');
    const reportRiskScore = document.getElementById('reportRiskScore');
    const reportEvidenceSummaryPara = document.getElementById('reportEvidenceSummaryPara');
    const reportVisualStatus = document.getElementById('reportVisualStatus');
    const reportVisualScore = document.getElementById('reportVisualScore');
    const reportTemporalStatus = document.getElementById('reportTemporalStatus');
    const reportTemporalScore = document.getElementById('reportTemporalScore');
    const reportFrequencyStatus = document.getElementById('reportFrequencyStatus');
    const reportFrequencyScore = document.getElementById('reportFrequencyScore');
    const reportStabilityPara = document.getElementById('reportStabilityPara');

    // Modals
    const howItWorksModal = document.getElementById('howItWorksModal');
    const closeHowItWorksBtn = document.getElementById('closeHowItWorksBtn');
    const aboutModal = document.getElementById('aboutModal');
    const closeAboutBtn = document.getElementById('closeAboutBtn');
    const historyModal = document.getElementById('historyModal');
    const closeHistoryBtn = document.getElementById('closeHistoryBtn');
    const modalHistoryTableBody = document.getElementById('modalHistoryTableBody');
    const modalHistoryCountText = document.getElementById('modalHistoryCountText');
    const btnClearHistoryBtn = document.getElementById('btnClearHistoryBtn');
    const btnRestoreHistoryBtn = document.getElementById('btnRestoreHistoryBtn');
    const historyConfirmModal = document.getElementById('historyConfirmModal');
    const historyConfirmTitle = document.getElementById('historyConfirmTitle');
    const historyConfirmMessage = document.getElementById('historyConfirmMessage');
    const cancelHistoryConfirmBtn = document.getElementById('cancelHistoryConfirmBtn');
    const confirmHistoryActionBtn = document.getElementById('confirmHistoryActionBtn');
    const footerLinkHowItWorks = document.getElementById('footerLinkHowItWorks');
    const footerLinkAbout = document.getElementById('footerLinkAbout');

    // Toast Container
    const toastContainer = document.getElementById('toastContainer');

    // =========================================================================
    // Application State
    // =========================================================================
    let currentSelectedFile = null;
    let activeJobId = null;
    let activeResultData = null;
    let pollingInterval = null;
    const HIDDEN_HISTORY_STORAGE_KEY = 'deepguard_hidden_history_v1';
    let hiddenHistoryIds = new Set();
    let recentHistoryRecords = [];
    let modalHistoryRecords = [];
    let currentModalVisibleJobIds = [];
    let pendingHistoryAction = null;
    let historyConfirmReturnFocus = null;

    // =========================================================================
    // UI Helpers: Navigation & Step Transitions
    // =========================================================================
    function setStep(targetStepEl) {
        flowSteps.forEach(step => step.classList.remove('active'));
        targetStepEl.classList.add('active');
        window.scrollTo({ top: 0, behavior: 'smooth' });

        if (window.DeepGuardTelemetry) {
            window.DeepGuardTelemetry.trackEvent('step_view', { step: targetStepEl.id });
        }
    }

    function showToast(message, duration = 3200) {
        const toast = document.createElement('div');
        toast.className = 'toast';
        toast.innerHTML = `
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="10"/>
                <line x1="12" y1="16" x2="12" y2="12"/>
                <line x1="12" y1="8" x2="12.01" y2="8"/>
            </svg>
            <span>${message}</span>
        `;
        toastContainer.appendChild(toast);
        setTimeout(() => {
            toast.style.opacity = '0';
            toast.style.transform = 'translateY(6px)';
            setTimeout(() => toast.remove(), 250);
        }, duration);
    }

    function readHiddenHistoryIds() {
        try {
            const storedIds = window.localStorage.getItem(HIDDEN_HISTORY_STORAGE_KEY);
            if (storedIds === null) return new Set();

            const parsedIds = JSON.parse(storedIds);
            if (!Array.isArray(parsedIds)) {
                throw new TypeError('Stored hidden history must be an array.');
            }
            return new Set(parsedIds.filter(id => typeof id === 'string' && id.trim()));
        } catch (error) {
            console.error('Could not read locally hidden history:', error);
            showToast('Could not load this device’s hidden-history settings.');
            return new Set();
        }
    }

    hiddenHistoryIds = readHiddenHistoryIds();

    function persistHiddenHistoryIds() {
        try {
            window.localStorage.setItem(
                HIDDEN_HISTORY_STORAGE_KEY,
                JSON.stringify([...hiddenHistoryIds])
            );
            return true;
        } catch (error) {
            console.error('Could not save locally hidden history:', error);
            return false;
        }
    }

    function uniqueHistoryRecords(records) {
        const seenJobIds = new Set();
        return (Array.isArray(records) ? records : []).filter(record => {
            const jobId = typeof record?.job_id === 'string' ? record.job_id.trim() : '';
            if (!jobId || seenJobIds.has(jobId)) return false;
            seenJobIds.add(jobId);
            return true;
        });
    }

    function visibleHistoryRecords(records) {
        return uniqueHistoryRecords(records).filter(record => !hiddenHistoryIds.has(record.job_id));
    }

    function openHistoryConfirmation({ title, message, confirmLabel, action }) {
        pendingHistoryAction = action;
        historyConfirmReturnFocus = document.activeElement;
        historyConfirmTitle.textContent = title;
        historyConfirmMessage.textContent = message;
        confirmHistoryActionBtn.textContent = confirmLabel;
        historyConfirmModal.hidden = false;
        historyConfirmModal.classList.add('active');
        historyConfirmModal.setAttribute('aria-hidden', 'false');
        document.body.style.overflow = 'hidden';
        cancelHistoryConfirmBtn.focus();
    }

    function closeHistoryConfirmation() {
        if (!historyConfirmModal.classList.contains('active')) return;
        historyConfirmModal.classList.remove('active');
        historyConfirmModal.hidden = true;
        historyConfirmModal.setAttribute('aria-hidden', 'true');
        if (![howItWorksModal, aboutModal, historyModal].some(modal => modal.classList.contains('active'))) {
            document.body.style.overflow = '';
        }
        pendingHistoryAction = null;
        if (historyConfirmReturnFocus?.isConnected) historyConfirmReturnFocus.focus();
        historyConfirmReturnFocus = null;
    }

    historyConfirmModal.addEventListener('keydown', (event) => {
        if (event.key !== 'Tab') return;
        const focusableButtons = [...historyConfirmModal.querySelectorAll('button:not(:disabled)')];
        const firstButton = focusableButtons[0];
        const lastButton = focusableButtons[focusableButtons.length - 1];
        if (event.shiftKey && document.activeElement === firstButton) {
            event.preventDefault();
            lastButton.focus();
        } else if (!event.shiftKey && document.activeElement === lastButton) {
            event.preventDefault();
            firstButton.focus();
        }
    });

    function openModal(modalEl) {
        modalEl.classList.add('active');
        document.body.style.overflow = 'hidden';
    }

    function closeModal(modalEl) {
        modalEl.classList.remove('active');
        document.body.style.overflow = '';
    }

    function closeMobileNav(restoreFocus = false) {
        mobileNavPanel.classList.remove('is-open');
        mobileNavBackdrop.hidden = true;
        mobileNavToggle.setAttribute('aria-expanded', 'false');
        mobileNavToggle.setAttribute('aria-label', 'Open navigation menu');
        mobileNavPanel.setAttribute('aria-hidden', window.innerWidth <= 768 ? 'true' : 'false');
        document.body.style.overflow = '';
        if (restoreFocus) mobileNavToggle.focus();
    }

    mobileNavToggle.addEventListener('click', () => {
        if (mobileNavPanel.classList.contains('is-open')) {
            closeMobileNav(true);
            return;
        }
        mobileNavPanel.classList.add('is-open');
        mobileNavBackdrop.hidden = false;
        mobileNavToggle.setAttribute('aria-expanded', 'true');
        mobileNavToggle.setAttribute('aria-label', 'Close navigation menu');
        mobileNavPanel.setAttribute('aria-hidden', 'false');
        document.body.style.overflow = 'hidden';
    });

    mobileNavBackdrop.addEventListener('click', () => closeMobileNav(true));
    mobileNavPanel.addEventListener('click', (e) => {
        if (e.target.closest('button')) closeMobileNav();
    }, true);
    window.addEventListener('resize', () => {
        if (window.innerWidth > 768 && mobileNavPanel.classList.contains('is-open')) {
            closeMobileNav();
        }
    });

    // Modal listeners
    navHowItWorks.addEventListener('click', () => openModal(howItWorksModal));
    heroHowItWorksBtn.addEventListener('click', () => openModal(howItWorksModal));
    footerLinkHowItWorks.addEventListener('click', (e) => { e.preventDefault(); openModal(howItWorksModal); });
    closeHowItWorksBtn.addEventListener('click', () => closeModal(howItWorksModal));

    navAbout.addEventListener('click', () => openModal(aboutModal));
    footerLinkAbout.addEventListener('click', (e) => { e.preventDefault(); openModal(aboutModal); });
    closeAboutBtn.addEventListener('click', () => closeModal(aboutModal));

    navHistoryBtn.addEventListener('click', () => {
        openModal(historyModal);
        loadFullHistoryModal();
    });
    closeHistoryBtn.addEventListener('click', () => closeModal(historyModal));
    cancelHistoryConfirmBtn.addEventListener('click', closeHistoryConfirmation);
    historyConfirmModal.addEventListener('click', (e) => {
        if (e.target === historyConfirmModal) closeHistoryConfirmation();
    });
    confirmHistoryActionBtn.addEventListener('click', () => {
        const action = pendingHistoryAction;
        closeHistoryConfirmation();
        if (action) action();
    });

    // Close modal on click outside card
    [howItWorksModal, aboutModal, historyModal].forEach(modal => {
        modal.addEventListener('click', (e) => {
            if (e.target === modal) closeModal(modal);
        });
    });

    // Close on Escape key
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            if (historyConfirmModal.classList.contains('active')) {
                closeHistoryConfirmation();
                return;
            }
            if (mobileNavPanel.classList.contains('is-open')) closeMobileNav(true);
            closeModal(howItWorksModal);
            closeModal(aboutModal);
            closeModal(historyModal);
        }
    });

    // Hero CTA button scrolls smoothly to the upload panel
    heroCtaBtn.addEventListener('click', () => {
        uploadSectionAnchor.scrollIntoView({ behavior: 'smooth' });
        fileInput.click();
    });

    navAnalyze.addEventListener('click', () => {
        setStep(stepUpload);
    });

    navStartNewBtn.addEventListener('click', () => {
        resetToUpload();
        setStep(stepUpload);
    });

    btnBackToHomeFromResult.addEventListener('click', () => {
        resetToUpload();
        setStep(stepUpload);
    });

    // Step Inter-Navigation
    btnViewEvidence.addEventListener('click', () => setStep(stepEvidence));
    btnBackToResultFromEvidence.addEventListener('click', () => setStep(stepResult));
    btnGoToStabilityFromEvidence.addEventListener('click', () => setStep(stepStability));

    btnRunStability.addEventListener('click', () => setStep(stepStability));
    btnBackToResultFromStability.addEventListener('click', () => setStep(stepResult));
    btnGoToReportFromStability.addEventListener('click', () => setStep(stepReport));

    btnOpenReport.addEventListener('click', () => setStep(stepReport));
    btnBackToResultFromReport.addEventListener('click', () => setStep(stepResult));

    // =========================================================================
    // File Ingestion & Drag-and-Drop
    // =========================================================================
    browseFilesBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    dropzone.addEventListener('click', () => {
        if (!currentSelectedFile) fileInput.click();
    });

    dropzone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            fileInput.click();
        }
    });

    ['dragenter', 'dragover'].forEach(evt => {
        dropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(evt => {
        dropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
        });
    });

    dropzone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files && files.length > 0) {
            validateAndSelectFile(files[0]);
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files && fileInput.files.length > 0) {
            validateAndSelectFile(fileInput.files[0]);
        }
    });

    removeFileBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        resetToUpload();
    });

    closeErrorBtn.addEventListener('click', hideUploadError);

    function showUploadError(msg) {
        uploadErrorText.textContent = msg;
        uploadErrorAlert.classList.remove('hidden');
    }

    function hideUploadError() {
        uploadErrorAlert.classList.add('hidden');
    }

    function resetToUpload() {
        currentSelectedFile = null;
        activeJobId = null;
        activeResultData = null;
        if (pollingInterval) clearInterval(pollingInterval);

        fileInput.value = '';
        dropzoneSelected.classList.add('hidden');
        dropzoneEmpty.classList.remove('hidden');
        startAnalyzeBtn.disabled = true;
        hideUploadError();

        if (resultDisplayVideo) {
            resultDisplayVideo.pause();
            resultDisplayVideo.removeAttribute('src');
            resultDisplayVideo.load();
        }
    }

    function validateAndSelectFile(file) {
        hideUploadError();

        if (!file || file.size === 0) {
            showUploadError('The selected file is empty (0 bytes). Please choose a valid file.');
            return;
        }

        const ext = file.name.substring(file.name.lastIndexOf('.')).toLowerCase();
        const isImage = /\.(jpg|jpeg|png|webp|bmp)$/i.test(ext);
        const isVideo = /\.(mp4|mov|avi|mkv|webm)$/i.test(ext);

        if (!isImage && !isVideo) {
            showUploadError(`Unsupported file format '${ext}'. DeepGuard supports JPG, PNG, WEBP, BMP, and MP4, MOV, AVI, MKV.`);
            return;
        }

        const maxImageBytes = 50 * 1024 * 1024;
        const maxVideoBytes = 500 * 1024 * 1024;

        if (isImage && file.size > maxImageBytes) {
            showUploadError(`Image is too large (${(file.size / (1024 * 1024)).toFixed(1)} MB). Maximum allowed size for images is 50 MB.`);
            return;
        }

        if (isVideo && file.size > maxVideoBytes) {
            showUploadError(`Video is too large (${(file.size / (1024 * 1024)).toFixed(1)} MB). Maximum allowed size for videos is 500 MB.`);
            return;
        }

        currentSelectedFile = file;
        selectedFileName.textContent = file.name;
        selectedFileSize.textContent = (file.size / (1024 * 1024)).toFixed(2) + ' MB';

        // Thumbnails
        imagePreviewThumb.classList.add('hidden');
        videoPreviewThumb.classList.add('hidden');
        genericFileIcon.classList.add('hidden');

        if (isImage) {
            const reader = new FileReader();
            reader.onload = (e) => {
                imagePreviewThumb.src = e.target.result;
                imagePreviewThumb.classList.remove('hidden');
            };
            reader.readAsDataURL(file);
        } else if (isVideo) {
            try {
                videoPreviewThumb.src = URL.createObjectURL(file);
                videoPreviewThumb.classList.remove('hidden');
            } catch (_) {
                genericFileIcon.classList.remove('hidden');
            }
        }

        dropzoneEmpty.classList.add('hidden');
        dropzoneSelected.classList.remove('hidden');
        startAnalyzeBtn.disabled = false;
    }

    // =========================================================================
    // Analysis Dispatch & Progress Polling
    // =========================================================================
    startAnalyzeBtn.addEventListener('click', async () => {
        if (!currentSelectedFile) return;

        hideUploadError();
        startAnalyzeBtn.disabled = true;

        const isVideo = /\.(mp4|mov|avi|mkv|webm)$/i.test(currentSelectedFile.name);
        processingFileName.textContent = currentSelectedFile.name;
        processingTypeBadge.textContent = isVideo ? 'VIDEO' : 'IMAGE';
        processingMediaIcon.textContent = isVideo ? '🎬' : '🖼️';

        setStep(stepProcessing);
        updateProgressUI(5, 'Uploading media to server...', 1);

        const formData = new FormData();
        formData.append('file', currentSelectedFile);

        try {
            const res = await fetch(`${API_BASE}/api/v1/upload`, {
                method: 'POST',
                body: formData,
            });

            if (!res.ok) {
                const errData = await res.json().catch(() => ({ detail: 'Upload failed' }));
                throw new Error(errData.detail || `Server error (${res.status})`);
            }

            const uploadData = await res.json();
            activeJobId = uploadData.job_id;

            if (window.DeepGuardTelemetry) {
                window.DeepGuardTelemetry.trackEvent('analysis_started', {
                    media_type: isVideo ? 'video' : 'image',
                    file_size_mb: (currentSelectedFile.size / (1024 * 1024)).toFixed(2),
                });
            }

            startPollingProgress(activeJobId);

        } catch (err) {
            console.error('Upload failed:', err);
            setStep(stepUpload);
            showUploadError(`Analysis could not be started: ${err.message}`);
            startAnalyzeBtn.disabled = false;
        }
    });

    function startPollingProgress(jobId) {
        if (pollingInterval) clearInterval(pollingInterval);

        pollingInterval = setInterval(async () => {
            try {
                const res = await fetch(`${API_BASE}/api/v1/analysis/${jobId}/status`);
                if (!res.ok) {
                    throw new Error(`Failed to fetch job status (${res.status})`);
                }

                const statusData = await res.json();
                const pct = statusData.progress || 10;
                const msg = statusData.current_step || 'Inspecting media evidence...';

                // Determine active stage checklist index (1 to 4)
                let activeStageIdx = 1;
                if (pct >= 85) activeStageIdx = 4;
                else if (pct >= 55) activeStageIdx = 3;
                else if (pct >= 25) activeStageIdx = 2;

                updateProgressUI(pct, msg, activeStageIdx);

                if (statusData.status === 'completed') {
                    clearInterval(pollingInterval);
                    updateProgressUI(100, 'Analysis complete. Loading report...', 4);
                    setTimeout(() => fetchAndDisplayResult(jobId), 400);
                } else if (statusData.status === 'failed') {
                    clearInterval(pollingInterval);
                    setStep(stepUpload);
                    showUploadError(`Analysis failed: ${statusData.error || 'Server error occurred during processing.'}`);
                }
            } catch (err) {
                console.error('Polling error:', err);
            }
        }, 800);
    }

    function updateProgressUI(percent, message, activeStageIdx) {
        liveProgressBarFill.style.width = `${percent}%`;
        liveProgressPercent.textContent = `${percent}%`;
        liveProgressMessage.textContent = message;
        technicalStepLog.textContent = `[Progress ${percent}%] ${message}`;

        const stages = [stagePrep, stageVisual, stageConsistency, stageCombining];
        stages.forEach((el, idx) => {
            const stepNum = idx + 1;
            el.classList.remove('active', 'done');
            if (stepNum < activeStageIdx) {
                el.classList.add('done');
            } else if (stepNum === activeStageIdx) {
                el.classList.add('active');
            }
        });
    }

    // =========================================================================
    // Results Presentation & Binding
    // =========================================================================
    async function fetchAndDisplayResult(jobId) {
        try {
            const res = await fetch(`${API_BASE}/api/v1/analysis/${jobId}/result`);
            if (!res.ok) {
                throw new Error(`Failed to retrieve results (${res.status})`);
            }

            const data = await res.json();
            activeResultData = data;

            renderResultScreen(data);
            renderEvidenceScreen(data);
            renderStabilityScreen(data);
            renderReportScreen(data);

            setStep(stepResult);
            loadRecentAnalysesFeed(); // Refresh recent feed on home screen

        } catch (err) {
            console.error('Result load error:', err);
            setStep(stepUpload);
            showUploadError(`Could not load analysis results: ${err.message}`);
        }
    }

    function renderResultScreen(data) {
        const isVideo = data.media_type === 'video';
        resultFileName.textContent = data.media_name || 'media_file';
        resultTimestampText.textContent = `Analyzed on ${new Date().toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })}`;

        // Media specs
        const faceStatus = (data.evidence && data.evidence.face_detected) ? 'Face localized' : 'No usable face';
        resultMetaSpecs.textContent = `${isVideo ? 'Video' : 'Image'} • ${faceStatus}`;

        // Left Media Display
        resultDisplayImg.classList.add('hidden');
        resultDisplayVideo.classList.add('hidden');

        if (currentSelectedFile) {
            if (isVideo) {
                resultDisplayVideo.src = URL.createObjectURL(currentSelectedFile);
                resultDisplayVideo.classList.remove('hidden');
            } else {
                resultDisplayImg.src = URL.createObjectURL(currentSelectedFile);
                resultDisplayImg.classList.remove('hidden');
            }
        } else {
            const visualizations = data.visualizations || data.vis_assets || {};
            if (visualizations.boxed_image) {
                resultDisplayImg.src = visualizations.boxed_image;
                resultDisplayImg.classList.remove('hidden');
            }
        }

        // Verdict & Banner treatment
        const verdict = (data.prediction || 'INCONCLUSIVE').toUpperCase();
        verdictBanner.classList.remove('verdict-real', 'verdict-fake', 'verdict-inconclusive');

        if (verdict.includes('REAL')) {
            verdictBanner.classList.add('verdict-real');
            verdictHeading.textContent = 'LIKELY REAL';
            verdictExplanation.textContent = 'The available evidence is more consistent with an authentic recording.';
            verdictSvgIcon.innerHTML = '<polyline points="20 6 9 17 4 12"/>';
        } else if (verdict.includes('FAKE')) {
            verdictBanner.classList.add('verdict-fake');
            verdictHeading.textContent = 'POSSIBLY FAKE';
            verdictExplanation.textContent = 'The analysis found inconsistencies that may indicate manipulation.';
            verdictSvgIcon.innerHTML = '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>';
        } else {
            verdictBanner.classList.add('verdict-inconclusive');
            verdictHeading.textContent = 'INCONCLUSIVE';
            verdictExplanation.textContent = data.inconclusive_reason || 'The available facial or video evidence was not sufficient to make a reliable determination.';
            verdictSvgIcon.innerHTML = '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>';
        }

        // Deepfake Risk Score (0 - 100)
        const rawScore = (typeof data.raw_score === 'number') 
            ? data.raw_score 
            : (data.analysis && typeof data.analysis.composite === 'number')
                ? data.analysis.composite
                : null;

        if (rawScore === null) {
            riskScoreDisplay.textContent = 'N/A';
            riskScoreFill.style.width = '0%';
            riskScoreLabel.textContent = 'Unavailable (insufficient evidence)';
            riskScoreFill.style.backgroundColor = 'var(--status-inconclusive-accent)';
        } else {
            const riskScore = Math.round(rawScore * 100);
            riskScoreDisplay.textContent = `${riskScore} / 100`;
            riskScoreFill.style.width = `${riskScore}%`;
            if (riskScore < 38) {
                riskScoreFill.style.backgroundColor = 'var(--status-real-accent)';
                riskScoreLabel.textContent = 'Low Risk (Nominal)';
            } else if (riskScore > 55) {
                riskScoreFill.style.backgroundColor = 'var(--status-fake-accent)';
                riskScoreLabel.textContent = 'Elevated Risk';
            } else {
                riskScoreFill.style.backgroundColor = 'var(--status-inconclusive-accent)';
                riskScoreLabel.textContent = 'Uncertain Margin';
            }
        }

        // Evidence Summary Rows
        const checks = data.checks || {};

        // Visual
        const visualCheck = checks.visual || {};
        visualEvidenceDesc.textContent = visualCheck.summary || 'Analyzed facial boundaries and texture continuity';
        formatEvidenceBadge(visualEvidenceBadge, visualCheck.score);

        // Movement / Temporal
        const movementCheck = checks.movement || {};
        if (isVideo) {
            videoConsistencyDesc.textContent = movementCheck.summary || 'Temporal inter-frame flow and dynamics';
            formatEvidenceBadge(videoConsistencyBadge, movementCheck.score);
        } else {
            videoConsistencyDesc.textContent = 'Movement analysis is evaluated on multi-frame video files';
            videoConsistencyBadge.className = 'badge-status badge-neutral';
            videoConsistencyBadge.textContent = 'N/A (Image)';
        }

        // Frequency
        const patternCheck = checks.pattern || {};
        frequencyEvidenceDesc.textContent = patternCheck.summary || '2D Fourier azimuth spectral decay';
        formatEvidenceBadge(frequencyEvidenceBadge, patternCheck.score);
    }

    function formatEvidenceBadge(badgeEl, score) {
        if (typeof score !== 'number') {
            badgeEl.className = 'badge-status badge-neutral';
            badgeEl.textContent = 'Unavailable';
            return;
        }

        if (score > 0.45) {
            badgeEl.className = 'badge-status badge-anomalous';
            badgeEl.textContent = `Anomalous (${score.toFixed(2)})`;
        } else {
            badgeEl.className = 'badge-status badge-nominal';
            badgeEl.textContent = `Nominal (${score.toFixed(2)})`;
        }
    }

    // =========================================================================
    // Evidence Screen Binding
    // =========================================================================
    function renderEvidenceScreen(data) {
        const vis = data.visualizations || data.vis_assets || {};
        const evidence = data.evidence || {};
        const checks = data.checks || {};

        // Visual crop images
        if (vis.face_crop) {
            evidenceFaceCropImg.src = vis.face_crop;
            evidenceFaceCropImg.classList.remove('hidden');
        } else {
            evidenceFaceCropImg.classList.add('hidden');
        }

        if (vis.heatmap_crop || vis.boxed_image) {
            evidenceHeatmapCropImg.src = vis.heatmap_crop || vis.boxed_image;
            evidenceHeatmapCropImg.classList.remove('hidden');
        } else {
            evidenceHeatmapCropImg.classList.add('hidden');
        }

        if (vis.magnitude_spectrum) {
            evidenceSpectrumCropImg.src = vis.magnitude_spectrum;
            evidenceSpectrumCropImg.classList.remove('hidden');
        } else {
            evidenceSpectrumCropImg.classList.add('hidden');
        }

        // Timeline frames (for video)
        evidenceTimelineFrames.innerHTML = '';
        const frames = vis.suspicious_frames || evidence.suspicious_frames || [];
        if (frames.length > 0) {
            frames.forEach(frame => {
                const item = document.createElement('div');
                item.className = 'timeline-frame-item';
                const thumbSrc = frame.heatmap_b64 || frame.thumbnail_b64 || '';
                const timestamp = Number(frame.timestamp_sec);
                const score = Number(frame.composite_score);
                item.innerHTML = `
                    <img src="${thumbSrc}" class="timeline-frame-thumb" alt="Frame at ${Number.isFinite(timestamp) ? timestamp.toFixed(2) : 'unknown'} seconds">
                    <div class="timeline-frame-caption">${Number.isFinite(timestamp) ? `${timestamp.toFixed(2)}s` : 'Frame'} (${Number.isFinite(score) ? score.toFixed(3) : 'N/A'})</div>
                `;
                evidenceTimelineFrames.appendChild(item);
            });
        } else {
            evidenceTimelineFrames.innerHTML = `<div style="font-size: 0.85rem; color: var(--text-muted); padding: 8px;">Single-frame inspection completed.</div>`;
        }

        evidenceTemporalAttention.innerHTML = '';
        const attention = data.technical_details?.temporal_attention || [];
        if (attention.length > 0) {
            const heading = document.createElement('div');
            heading.className = 'temporal-attention-heading';
            heading.textContent = 'Learned temporal attention (model output)';
            evidenceTemporalAttention.appendChild(heading);
            attention.forEach((entry) => {
                const row = document.createElement('div');
                row.className = 'temporal-attention-row';
                const timestamp = Number(entry.timestamp_sec);
                const weight = Number(entry.weight);
                if (!Number.isFinite(weight) || weight < 0) return;
                const percent = Math.max(0, Math.min(100, weight * 100));
                row.innerHTML = `
                    <span>${Number.isFinite(timestamp) ? `${timestamp.toFixed(2)}s` : 'Frame'}</span>
                    <span class="temporal-attention-track"><span class="temporal-attention-fill" style="display:block;width:${percent}%"></span></span>
                    <span>${weight.toFixed(3)}</span>
                `;
                evidenceTemporalAttention.appendChild(row);
            });
        }

        // Technical details text
        const analysis = data.analysis || {};
        evidenceTechnicalScores.textContent = `Spatial: ${analysis.spatial ?? 'N/A'} • Temporal: ${analysis.temporal ?? 'N/A'} • Frequency: ${analysis.frequency ?? 'N/A'} • Fusion: ${analysis.composite ?? 'N/A'} (uncalibrated score) • Processing: ${data.processing_time_seconds ?? 'N/A'}s • Explanation: ${data.explanation_method || 'unavailable'}`;
    }

    // =========================================================================
    // Stability Screen Binding
    // =========================================================================
    function renderStabilityScreen(data) {
        const stab = data.stability || {};
        const status = stab.status || 'NOT AVAILABLE';

        stabilityStatusTitle.textContent = status;
        stabilityStatusPill.textContent = status;
        stabilityStatusPill.className = 'stability-badge-pill';

        if (status === 'STABLE') {
            stabilityStatusPill.classList.add('status-stable');
        } else if (status === 'MODERATELY STABLE') {
            stabilityStatusPill.classList.add('status-moderately');
        } else if (status === 'UNSTABLE') {
            stabilityStatusPill.classList.add('status-unstable');
        }

        stabilityExplanationPara.textContent = [
            stab.explanation || stab.recommendation,
            stab.method,
            'Stability is not evidence that the prediction is correct.'
        ].filter(Boolean).join(' ');
        stabilityMaxDeltaVal.textContent = (typeof stab.max_delta === 'number') ? stab.max_delta.toFixed(3) : 'N/A';
        stabilityVarianceVal.textContent = (typeof stab.score_variance === 'number') ? stab.score_variance.toFixed(4) : 'N/A';

        // Variants Table
        stabilityVariantsTableBody.innerHTML = '';
        const variants = stab.variants || [];
        if (variants.length > 0) {
            variants.forEach((v, idx) => {
                const tr = document.createElement('tr');
                const hasRiskScore = typeof v.score === 'number' && Number.isFinite(v.score);
                const risk = hasRiskScore ? Math.round(v.score * 100) : null;
                const baselineScore = variants[0]?.score;
                const hasBaselineScore = typeof baselineScore === 'number' && Number.isFinite(baselineScore);
                tr.innerHTML = `
                    <td><strong>${v.variant || `Test ${idx + 1}`}</strong></td>
                    <td>${v.prediction || 'Unavailable'}</td>
                    <td>${risk === null ? 'N/A' : `${risk} / 100`}</td>
                    <td>${idx === 0 ? 'Baseline' : (risk === null || !hasBaselineScore ? 'N/A' : `${risk - Math.round(baselineScore * 100)} pts`)}</td>
                `;
                stabilityVariantsTableBody.appendChild(tr);
            });
        }
    }

    // =========================================================================
    // Report Screen Binding & Print / Download Actions
    // =========================================================================
    function renderReportScreen(data) {
        reportJobId.textContent = data.job_id || 'dg-temp';
        reportDateText.textContent = new Date().toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' });
        reportFileName.textContent = data.media_name || 'media_file';
        reportMediaType.textContent = (data.media_type === 'video') ? 'Video Container' : 'Digital Photograph';
        reportVerdictText.textContent = data.prediction || 'Inconclusive';

        const rawScore = (typeof data.raw_score === 'number') 
            ? data.raw_score 
            : (data.analysis && typeof data.analysis.composite === 'number')
                ? data.analysis.composite
                : null;
        reportRiskScore.textContent = rawScore === null ? 'N/A' : `${Math.round(rawScore * 100)} / 100`;

        const checks = data.checks || {};
        reportVisualStatus.textContent = checks.visual?.status || 'Unavailable';
        reportVisualScore.textContent = typeof checks.visual?.score === 'number' ? checks.visual.score.toFixed(3) : 'N/A';

        reportTemporalStatus.textContent = checks.movement?.status || 'Unavailable';
        reportTemporalScore.textContent = typeof checks.movement?.score === 'number' ? checks.movement.score.toFixed(3) : 'N/A';

        reportFrequencyStatus.textContent = checks.pattern?.status || 'Unavailable';
        reportFrequencyScore.textContent = typeof checks.pattern?.score === 'number' ? checks.pattern.score.toFixed(3) : 'N/A';

        const stab = data.stability || {};
        reportStabilityPara.textContent = `Overall Rating: ${stab.status || 'NOT AVAILABLE'}. ${stab.explanation || 'Stability analysis is unavailable.'}`;
    }

    btnPrintReportBtn.addEventListener('click', () => {
        window.print();
    });

    btnDownloadJsonBtn.addEventListener('click', () => {
        if (!activeResultData) return;
        const blob = new Blob([JSON.stringify(activeResultData, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `DeepGuard_Report_${activeResultData.job_id || 'export'}.json`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        showToast('JSON report downloaded successfully');
    });

    // =========================================================================
    // History Loading (Home Feed & Modal)
    // =========================================================================
    function historyActionsMarkup(jobId, viewLabel, viewClass) {
        return `
            <td class="history-actions-cell">
                <div class="history-item-actions">
                    <button type="button" class="btn-outline btn-sm ${viewClass}" data-job="${jobId}">${viewLabel}</button>
                    <details class="history-item-menu">
                        <summary aria-label="More history actions">
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                                <circle cx="5" cy="12" r="1.7"/>
                                <circle cx="12" cy="12" r="1.7"/>
                                <circle cx="19" cy="12" r="1.7"/>
                            </svg>
                        </summary>
                        <div class="history-item-menu-actions">
                            <button type="button" class="history-remove-btn" data-job="${jobId}">Remove from my history</button>
                        </div>
                    </details>
                </div>
            </td>
        `;
    }

    function renderRecentAnalysesFeed() {
        const visibleRecords = visibleHistoryRecords(recentHistoryRecords).slice(0, 5);
        navHistoryCount.textContent = visibleRecords.length;

        if (visibleRecords.length === 0) {
            recentEmptyState.textContent = recentHistoryRecords.some(record => hiddenHistoryIds.has(record.job_id))
                ? 'No visible analysis history. Your records remain on the server; restore hidden history from Analysis History.'
                : 'No previous analyses found. Upload an image or video above to begin.';
            recentEmptyState.classList.remove('hidden');
            recentTable.classList.add('hidden');
            recentTableBody.innerHTML = '';
            return;
        }

        recentEmptyState.classList.add('hidden');
        recentTable.classList.remove('hidden');
        recentTableBody.innerHTML = '';

        visibleRecords.forEach(rec => {
            const tr = document.createElement('tr');
            const isVid = rec.media_type === 'video';
            const verdict = String(rec.prediction || (rec.status === 'completed' ? 'Completed' : rec.status || 'Unknown'));
            let badgeClass = 'badge-nominal';
            if (verdict.toLowerCase().includes('fake')) badgeClass = 'badge-anomalous';
            else if (verdict.toLowerCase().includes('inconclusive')) badgeClass = 'badge-neutral';

            tr.innerHTML = `
                <td style="font-size: 1.1rem;">${isVid ? '🎬' : '🖼️'}</td>
                <td style="font-weight: 500;">${rec.filename || 'media'}</td>
                <td style="color: var(--text-muted); font-size: 0.8rem;">${formatDateString(rec.created_at)}</td>
                <td><span class="badge-status ${badgeClass}">${verdict}</span></td>
                ${historyActionsMarkup(rec.job_id, 'View', 'view-history-btn')}
            `;
            recentTableBody.appendChild(tr);
        });
    }

    async function loadRecentAnalysesFeed() {
        try {
            const res = await fetch(`${API_BASE}/api/v1/history?limit=100`);
            if (!res.ok) throw new Error(`History request failed (${res.status})`);
            const data = await res.json();
            recentHistoryRecords = uniqueHistoryRecords(data.history);
            renderRecentAnalysesFeed();
        } catch (err) {
            console.warn('Could not load recent history:', err);
        }
    }

    function appendStatusLine(panel, text) {
        const line = document.createElement('p');
        line.textContent = text;
        panel.appendChild(line);
    }

    async function loadSystemStatus() {
        datasetStatusPanel.textContent = 'Loading...';
        modelStatusPanel.textContent = 'Loading...';
        try {
            const [datasetResponse, modelsResponse, trainingResponse] = await Promise.all([
                fetch(`${API_BASE}/api/v1/status/dataset`),
                fetch(`${API_BASE}/api/v1/status/models`),
                fetch(`${API_BASE}/api/v1/status/training`)
            ]);
            if (!datasetResponse.ok || !modelsResponse.ok || !trainingResponse.ok) {
                throw new Error('One or more status endpoints returned an error.');
            }
            const [dataset, models, training] = await Promise.all([
                datasetResponse.json(),
                modelsResponse.json(),
                trainingResponse.json()
            ]);

            datasetStatusPanel.textContent = '';
            appendStatusLine(datasetStatusPanel, dataset.message);
            appendStatusLine(datasetStatusPanel, `Authorized source records: ${dataset.authorized_source_count}`);
            Object.entries(dataset.sample_counts || {}).forEach(([name, count]) => {
                appendStatusLine(datasetStatusPanel, `${name.replace('_', ' ')}: ${count}/${dataset.expected_per_class}`);
            });
            (dataset.sources || []).forEach(source => {
                appendStatusLine(datasetStatusPanel, `${source.dataset_name} — ${source.license}`);
            });

            modelStatusPanel.textContent = '';
            ['spatial', 'temporal'].forEach(name => {
                const model = models[name];
                appendStatusLine(modelStatusPanel, `${name}: ${model.present ? 'checkpoint present' : 'checkpoint missing'} (${model.checkpoint})`);
            });
            appendStatusLine(modelStatusPanel, 'Checkpoint compatibility is validated during inference, not by this status check.');
            ['image', 'video'].forEach(name => {
                const run = training[name];
                appendStatusLine(
                    modelStatusPanel,
                    run.available
                        ? `${name} evaluation report: ${run.report}`
                        : `${name} demo training report: not available`
                );
            });
        } catch (error) {
            datasetStatusPanel.textContent = 'Could not load dataset status.';
            modelStatusPanel.textContent = 'Could not load model and training status.';
            console.error('System status request failed:', error);
        }
    }

    function renderFullHistoryModal() {
        const visibleRecords = visibleHistoryRecords(modalHistoryRecords);
        currentModalVisibleJobIds = visibleRecords.map(record => record.job_id);
        modalHistoryCountText.textContent = `${visibleRecords.length} visible of ${modalHistoryRecords.length} records`;
        btnClearHistoryBtn.disabled = visibleRecords.length === 0;
        btnRestoreHistoryBtn.classList.toggle('hidden', hiddenHistoryIds.size === 0);

        if (visibleRecords.length === 0) {
            const explanation = hiddenHistoryIds.size > 0
                ? 'Your analysis records remain stored on the server. Restore hidden history to show them again on this device.'
                : 'No analysis records are available yet. New analyses will appear here automatically.';
            modalHistoryTableBody.innerHTML = `
                <tr>
                    <td colspan="5" class="history-empty-cell">
                        <div class="history-empty-state">
                            <strong>No visible analysis history</strong>
                            <p>${explanation}</p>
                        </div>
                    </td>
                </tr>
            `;
            return;
        }

        modalHistoryTableBody.innerHTML = '';
        visibleRecords.forEach(rec => {
            const tr = document.createElement('tr');
            const isVid = rec.media_type === 'video';
            const verdict = String(rec.prediction || (rec.status === 'completed' ? 'Completed' : rec.status || 'Unknown'));
            let badgeClass = 'badge-nominal';
            if (verdict.toLowerCase().includes('fake')) badgeClass = 'badge-anomalous';
            else if (verdict.toLowerCase().includes('inconclusive')) badgeClass = 'badge-neutral';

            tr.innerHTML = `
                <td style="font-size: 1.1rem;">${isVid ? '🎬' : '🖼️'}</td>
                <td style="font-weight: 500;">${rec.filename || 'media'}</td>
                <td style="color: var(--text-muted); font-size: 0.8rem;">${formatDateString(rec.created_at)}</td>
                <td><span class="badge-status ${badgeClass}">${verdict}</span></td>
                ${historyActionsMarkup(rec.job_id, 'Inspect', 'modal-view-btn')}
            `;
            modalHistoryTableBody.appendChild(tr);
        });
    }

    async function loadFullHistoryModal() {
        try {
            const res = await fetch(`${API_BASE}/api/v1/history?limit=100`);
            if (!res.ok) throw new Error(`History request failed (${res.status})`);
            const data = await res.json();
            modalHistoryRecords = uniqueHistoryRecords(data.history);
            renderFullHistoryModal();
        } catch (err) {
            console.error('History modal error:', err);
        }
    }

    function persistHistoryVisibilityChange(message) {
        const saved = persistHiddenHistoryIds();
        renderFullHistoryModal();
        renderRecentAnalysesFeed();
        showToast(saved
            ? message
            : `${message} This change may not persist after refresh because browser storage is unavailable.`);
    }

    function hideHistoryRecords(jobIds) {
        const idsToHide = [...new Set(jobIds.filter(jobId => typeof jobId === 'string' && jobId))];
        if (idsToHide.length === 0) return;
        idsToHide.forEach(jobId => hiddenHistoryIds.add(jobId));
        persistHistoryVisibilityChange('History hidden on this device. Server records are unchanged.');
        (historyModal.classList.contains('active') ? btnRestoreHistoryBtn : btnRefreshRecent).focus();
    }

    function restoreHiddenHistory() {
        if (hiddenHistoryIds.size === 0) {
            showToast('There is no hidden history to restore.');
            return;
        }
        hiddenHistoryIds.clear();
        persistHistoryVisibilityChange('Hidden history restored on this device.');
        (modalHistoryTableBody.querySelector('.modal-view-btn') || closeHistoryBtn).focus();
    }

    function handleHistoryListClick(event) {
        const target = event.target instanceof Element ? event.target : null;
        const removeButton = target?.closest('.history-remove-btn');
        if (removeButton) {
            const jobId = removeButton.getAttribute('data-job');
            if (!jobId) return;
            openHistoryConfirmation({
                title: 'Remove this record from your history?',
                message: 'This will hide the record from this device only. The original analysis record and files will remain stored on the server.',
                confirmLabel: 'Remove from my history',
                action: () => hideHistoryRecords([jobId])
            });
            return;
        }

        const viewButton = target?.closest('.view-history-btn, .modal-view-btn');
        if (!viewButton) return;
        const jobId = viewButton.getAttribute('data-job');
        if (viewButton.classList.contains('modal-view-btn')) closeModal(historyModal);
        if (jobId) fetchAndDisplayResult(jobId);
    }

    recentTableBody.addEventListener('click', handleHistoryListClick);
    modalHistoryTableBody.addEventListener('click', handleHistoryListClick);

    btnClearHistoryBtn.addEventListener('click', () => {
        const visibleIds = [...currentModalVisibleJobIds];
        if (visibleIds.length === 0) return;
        openHistoryConfirmation({
            title: 'Clear history on this device?',
            message: 'Clear your analysis history from this device?\n\nThis will hide your previous analysis records from this application’s history view on this device. Your original records will remain stored on the server.',
            confirmLabel: 'Clear History',
            action: () => hideHistoryRecords(visibleIds)
        });
    });

    btnRestoreHistoryBtn.addEventListener('click', restoreHiddenHistory);

    btnRefreshRecent.addEventListener('click', () => {
        loadRecentAnalysesFeed();
        showToast('Recent analyses refreshed');
    });
    btnRefreshSystemStatus.addEventListener('click', loadSystemStatus);

    function formatDateString(dateStr) {
        if (!dateStr) return 'Just now';
        try {
            const d = new Date(dateStr);
            return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
        } catch (_) {
            return dateStr;
        }
    }

    // Initial feed fetch on page load
    loadRecentAnalysesFeed();
    loadSystemStatus();

})();
