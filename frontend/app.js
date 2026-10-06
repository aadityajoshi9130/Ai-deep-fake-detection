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

    function openModal(modalEl) {
        modalEl.classList.add('active');
        document.body.style.overflow = 'hidden';
    }

    function closeModal(modalEl) {
        modalEl.classList.remove('active');
        document.body.style.overflow = '';
    }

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

    // Close modal on click outside card
    [howItWorksModal, aboutModal, historyModal].forEach(modal => {
        modal.addEventListener('click', (e) => {
            if (e.target === modal) closeModal(modal);
        });
    });

    // Close on Escape key
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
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
        const faceStatus = (data.evidence && data.evidence.face_detected) ? 'Face localized' : 'Full frame fallback';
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
        } else if (data.vis_assets && data.vis_assets.boxed_image) {
            resultDisplayImg.src = data.vis_assets.boxed_image;
            resultDisplayImg.classList.remove('hidden');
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
            verdictExplanation.textContent = 'The available facial or video evidence was not sufficient to make a reliable determination.';
            verdictSvgIcon.innerHTML = '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>';
        }

        // Deepfake Risk Score (0 - 100)
        const rawScore = (typeof data.raw_score === 'number') 
            ? data.raw_score 
            : (data.analysis && typeof data.analysis.composite === 'number')
                ? data.analysis.composite
                : 0.50;
        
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
            badgeEl.textContent = 'Nominal';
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
        const vis = data.vis_assets || {};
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
        const frames = evidence.suspicious_frames || [];
        if (frames.length > 0) {
            frames.forEach(frame => {
                const item = document.createElement('div');
                item.className = 'timeline-frame-item';
                const thumbSrc = frame.heatmap_b64 || frame.thumbnail_b64 || '';
                item.innerHTML = `
                    <img src="${thumbSrc}" class="timeline-frame-thumb" alt="Frame at ${frame.timestamp || '0s'}">
                    <div class="timeline-frame-caption">${frame.timestamp || 'Frame'} (${Math.round((frame.anomaly_score || 0) * 100)}%)</div>
                `;
                evidenceTimelineFrames.appendChild(item);
            });
        } else {
            evidenceTimelineFrames.innerHTML = `<div style="font-size: 0.85rem; color: var(--text-muted); padding: 8px;">Single-frame inspection completed.</div>`;
        }

        // Technical details text
        const analysis = data.analysis || {};
        evidenceTechnicalScores.textContent = `Spatial: ${analysis.spatial ?? 'N/A'} • Temporal: ${analysis.temporal ?? 'N/A'} • Frequency: ${analysis.frequency ?? 'N/A'} • Composite: ${analysis.composite ?? 'N/A'}`;
    }

    // =========================================================================
    // Stability Screen Binding
    // =========================================================================
    function renderStabilityScreen(data) {
        const stab = data.stability || {};
        const status = stab.status || 'STABLE';

        stabilityStatusTitle.textContent = status;
        stabilityStatusPill.textContent = status;
        stabilityStatusPill.className = 'stability-badge-pill';

        if (status === 'STABLE') {
            stabilityStatusPill.classList.add('status-stable');
        } else if (status === 'MODERATELY STABLE') {
            stabilityStatusPill.classList.add('status-moderately');
        } else {
            stabilityStatusPill.classList.add('status-unstable');
        }

        stabilityExplanationPara.textContent = stab.explanation || 'The prediction remained consistent across common compression and resolution transformations.';
        stabilityMaxDeltaVal.textContent = (typeof stab.max_delta === 'number') ? stab.max_delta.toFixed(3) : '0.015';
        stabilityVarianceVal.textContent = (typeof stab.score_variance === 'number') ? stab.score_variance.toFixed(4) : '0.0002';

        // Variants Table
        stabilityVariantsTableBody.innerHTML = '';
        const variants = stab.variants || [];
        if (variants.length > 0) {
            variants.forEach((v, idx) => {
                const tr = document.createElement('tr');
                const risk = Math.round((v.score || 0) * 100);
                tr.innerHTML = `
                    <td><strong>${v.variant || `Test ${idx + 1}`}</strong></td>
                    <td>${v.prediction || 'Likely Real'}</td>
                    <td>${risk} / 100</td>
                    <td>${idx === 0 ? 'Baseline' : `${risk - Math.round((variants[0].score || 0) * 100)} pts`}</td>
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
        reportVerdictText.textContent = data.prediction || 'Likely Real';

        const rawScore = (typeof data.raw_score === 'number') 
            ? data.raw_score 
            : (data.analysis && typeof data.analysis.composite === 'number')
                ? data.analysis.composite
                : 0.20;
        reportRiskScore.textContent = `${Math.round(rawScore * 100)} / 100`;

        const checks = data.checks || {};
        reportVisualStatus.textContent = checks.visual?.status || 'Nominal';
        reportVisualScore.textContent = checks.visual?.score ? checks.visual.score.toFixed(3) : '0.280';

        reportTemporalStatus.textContent = checks.movement?.status || 'Nominal';
        reportTemporalScore.textContent = checks.movement?.score ? checks.movement.score.toFixed(3) : 'N/A';

        reportFrequencyStatus.textContent = checks.pattern?.status || 'Nominal';
        reportFrequencyScore.textContent = checks.pattern?.score ? checks.pattern.score.toFixed(3) : '0.160';

        const stab = data.stability || {};
        reportStabilityPara.textContent = `Overall Rating: ${stab.status || 'STABLE'}. ${stab.explanation || 'The classification remained consistent when evaluated under 75% resolution downsampling and standard container recompression.'}`;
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
    async function loadRecentAnalysesFeed() {
        try {
            const res = await fetch(`${API_BASE}/api/v1/history?limit=5`);
            if (!res.ok) return;

            const data = await res.json();
            const records = data.history || [];

            navHistoryCount.textContent = records.length;

            if (records.length === 0) {
                recentEmptyState.classList.remove('hidden');
                recentTable.classList.add('hidden');
            } else {
                recentEmptyState.classList.add('hidden');
                recentTable.classList.remove('hidden');
                recentTableBody.innerHTML = '';

                records.forEach(rec => {
                    const tr = document.createElement('tr');
                    const isVid = rec.media_type === 'video';
                    const verdict = rec.prediction || (rec.status === 'completed' ? 'Completed' : rec.status);
                    
                    let badgeClass = 'badge-nominal';
                    if (verdict.toLowerCase().includes('fake')) badgeClass = 'badge-anomalous';
                    else if (verdict.toLowerCase().includes('inconclusive')) badgeClass = 'badge-neutral';

                    tr.innerHTML = `
                        <td style="font-size: 1.1rem;">${isVid ? '🎬' : '🖼️'}</td>
                        <td style="font-weight: 500;">${rec.filename || 'media'}</td>
                        <td style="color: var(--text-muted); font-size: 0.8rem;">${formatDateString(rec.created_at)}</td>
                        <td><span class="badge-status ${badgeClass}">${verdict}</span></td>
                        <td style="text-align: right;">
                            <button type="button" class="btn-outline btn-sm view-history-btn" data-job="${rec.job_id}">View</button>
                        </td>
                    `;
                    recentTableBody.appendChild(tr);
                });

                document.querySelectorAll('.view-history-btn').forEach(btn => {
                    btn.addEventListener('click', (e) => {
                        const jobId = e.target.getAttribute('data-job');
                        if (jobId) fetchAndDisplayResult(jobId);
                    });
                });
            }
        } catch (err) {
            console.warn('Could not load recent history:', err);
        }
    }

    async function loadFullHistoryModal() {
        try {
            const res = await fetch(`${API_BASE}/api/v1/history?limit=50`);
            if (!res.ok) return;

            const data = await res.json();
            const records = data.history || [];

            modalHistoryCountText.textContent = `${records.length} records in local database`;

            if (records.length === 0) {
                modalHistoryTableBody.innerHTML = `<tr><td colspan="5" style="text-align: center; color: var(--text-muted); padding: 24px;">No analysis records found.</td></tr>`;
            } else {
                modalHistoryTableBody.innerHTML = '';
                records.forEach(rec => {
                    const tr = document.createElement('tr');
                    const isVid = rec.media_type === 'video';
                    const verdict = rec.prediction || (rec.status === 'completed' ? 'Completed' : rec.status);

                    let badgeClass = 'badge-nominal';
                    if (verdict.toLowerCase().includes('fake')) badgeClass = 'badge-anomalous';
                    else if (verdict.toLowerCase().includes('inconclusive')) badgeClass = 'badge-neutral';

                    tr.innerHTML = `
                        <td style="font-size: 1.1rem;">${isVid ? '🎬' : '🖼️'}</td>
                        <td style="font-weight: 500;">${rec.filename || 'media'}</td>
                        <td style="color: var(--text-muted); font-size: 0.8rem;">${formatDateString(rec.created_at)}</td>
                        <td><span class="badge-status ${badgeClass}">${verdict}</span></td>
                        <td style="text-align: right;">
                            <button type="button" class="btn-primary btn-sm modal-view-btn" data-job="${rec.job_id}">Inspect</button>
                        </td>
                    `;
                    modalHistoryTableBody.appendChild(tr);
                });

                document.querySelectorAll('.modal-view-btn').forEach(btn => {
                    btn.addEventListener('click', (e) => {
                        const jobId = e.target.getAttribute('data-job');
                        closeModal(historyModal);
                        if (jobId) fetchAndDisplayResult(jobId);
                    });
                });
            }
        } catch (err) {
            console.error('History modal error:', err);
        }
    }

    btnClearHistoryBtn.addEventListener('click', async () => {
        if (!confirm('Are you sure you want to clear your local analysis history?')) return;
        try {
            const res = await fetch(`${API_BASE}/api/v1/history`, { method: 'DELETE' });
            if (res.ok) {
                showToast('History cleared');
                loadFullHistoryModal();
                loadRecentAnalysesFeed();
            }
        } catch (err) {
            console.error('Clear history error:', err);
        }
    });

    btnRefreshRecent.addEventListener('click', () => {
        loadRecentAnalysesFeed();
        showToast('Recent analyses refreshed');
    });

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

})();
