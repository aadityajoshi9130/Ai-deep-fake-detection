/**
 * DeepGuard AI - Cyber-Forensics Client Logic & Interactive UI Controller
 */

document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const dropzoneEmpty = document.getElementById('dropzoneEmpty');
    const dropzonePreview = document.getElementById('dropzonePreview');
    const imagePreview = document.getElementById('imagePreview');
    const videoPreview = document.getElementById('videoPreview');
    const previewFileName = document.getElementById('previewFileName');
    const previewFileMeta = document.getElementById('previewFileMeta');
    const clearFileBtn = document.getElementById('clearFileBtn');
    const startAnalyzeBtn = document.getElementById('startAnalyzeBtn');

    // Presets
    const presetAuthenticBtn = document.getElementById('presetAuthenticBtn');
    const presetSyntheticBtn = document.getElementById('presetSyntheticBtn');
    const presetVideoBtn = document.getElementById('presetVideoBtn');

    // Sections
    const uploadCard = document.getElementById('uploadCard');
    const scanningSection = document.getElementById('scanningSection');
    const resultsSection = document.getElementById('resultsSection');

    // Scanning Telemetry
    const scanStepTitle = document.getElementById('scanStepTitle');
    const scanStepSubtitle = document.getElementById('scanStepSubtitle');
    const scanProgressBar = document.getElementById('scanProgressBar');
    const scanPercentText = document.getElementById('scanPercentText');

    // Verdict Elements
    const verdictBanner = document.getElementById('verdictBanner');
    const verdictIcon = document.getElementById('verdictIcon');
    const verdictClassification = document.getElementById('verdictClassification');
    const verdictConfidence = document.getElementById('verdictConfidence');
    const verdictStability = document.getElementById('verdictStability');
    const verdictExplanation = document.getElementById('verdictExplanation');

    // Tri-View Meters
    const spatialScoreVal = document.getElementById('spatialScoreVal');
    const spatialScoreBar = document.getElementById('spatialScoreBar');
    const spatialRiskLabel = document.getElementById('spatialRiskLabel');

    const temporalScoreVal = document.getElementById('temporalScoreVal');
    const temporalScoreBar = document.getElementById('temporalScoreBar');
    const temporalRiskLabel = document.getElementById('temporalRiskLabel');

    const frequencyScoreVal = document.getElementById('frequencyScoreVal');
    const frequencyScoreBar = document.getElementById('frequencyScoreBar');
    const frequencyRiskLabel = document.getElementById('frequencyRiskLabel');

    // Evidence Assets
    const visBoxedImage = document.getElementById('visBoxedImage');
    const visHeatmapImage = document.getElementById('visHeatmapImage');
    const visSpectrumImage = document.getElementById('visSpectrumImage');
    const radialChartCanvas = document.getElementById('radialChartCanvas');

    // Timeline & Suspicious
    const timelineContainer = document.getElementById('timelineContainer');
    const noTimelineFallback = document.getElementById('noTimelineFallback');
    const timelineChartCanvas = document.getElementById('timelineChartCanvas');
    const suspiciousGallery = document.getElementById('suspiciousGallery');

    // Stability
    const stabilityStatusTag = document.getElementById('stabilityStatusTag');
    const stabilityDesc = document.getElementById('stabilityDesc');
    const stabilityMaxDelta = document.getElementById('stabilityMaxDelta');
    const stabilityVariance = document.getElementById('stabilityVariance');
    const variantsGrid = document.getElementById('variantsGrid');

    // Findings & Export
    const findingsList = document.getElementById('findingsList');
    const reanalyzeBtn = document.getElementById('reanalyzeBtn');
    const downloadReportBtn = document.getElementById('downloadReportBtn');

    // State
    let selectedFile = null;
    let currentJobId = null;
    let latestResultData = null;

    // -------------------------------------------------------------
    // Tab Switching
    // -------------------------------------------------------------
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabPanes = document.querySelectorAll('.tab-pane');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tabBtns.forEach(b => b.classList.remove('active'));
            tabPanes.forEach(p => p.classList.remove('active'));

            btn.classList.add('active');
            const targetTab = document.getElementById(btn.getAttribute('data-tab'));
            if (targetTab) {
                targetTab.classList.add('active');
            }
        });
    });

    // -------------------------------------------------------------
    // File Drag & Drop Handling
    // -------------------------------------------------------------
    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
        });
    });

    dropzone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            handleFileSelection(e.dataTransfer.files[0]);
        }
    });

    dropzoneEmpty.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files && fileInput.files.length > 0) {
            handleFileSelection(fileInput.files[0]);
        }
    });

    clearFileBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        resetFileInput();
    });

    function resetFileInput() {
        selectedFile = null;
        fileInput.value = '';
        dropzoneEmpty.classList.remove('hidden');
        dropzonePreview.classList.add('hidden');
        imagePreview.classList.add('hidden');
        videoPreview.classList.add('hidden');
        imagePreview.src = '';
        videoPreview.src = '';
    }

    function handleFileSelection(file) {
        selectedFile = file;
        const ext = file.name.split('.').pop().toLowerCase();
        const isVideo = ['mp4', 'mov', 'avi', 'mkv', 'webm'].includes(ext);

        dropzoneEmpty.classList.add('hidden');
        dropzonePreview.classList.remove('hidden');

        previewFileName.textContent = file.name;
        const sizeMB = (file.size / (1024 * 1024)).toFixed(2);
        previewFileMeta.textContent = `${isVideo ? 'Video' : 'Image'} • ${sizeMB} MB • .${ext.toUpperCase()}`;

        const url = URL.createObjectURL(file);
        if (isVideo) {
            imagePreview.classList.add('hidden');
            videoPreview.classList.remove('hidden');
            videoPreview.src = url;
        } else {
            videoPreview.classList.add('hidden');
            imagePreview.classList.remove('hidden');
            imagePreview.src = url;
        }
    }

    // -------------------------------------------------------------
    // Preset Quick-Picks
    // -------------------------------------------------------------
    presetAuthenticBtn.addEventListener('click', () => runPresetSample('authentic'));
    presetSyntheticBtn.addEventListener('click', () => runPresetSample('synthetic'));
    presetVideoBtn.addEventListener('click', () => runPresetSample('video'));

    async function runPresetSample(sampleType) {
        try {
            initiateScanningUI(`Initializing ${sampleType} preset fixture...`);
            const response = await fetch(`/api/v1/samples/run/${sampleType}`, {
                method: 'POST',
            });
            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || 'Failed to start sample');
            }
            const data = await response.json();
            currentJobId = data.job_id;
            startPollingJob(currentJobId);
        } catch (error) {
            alert(`Error: ${error.message}`);
            revertToUploadUI();
        }
    }

    // -------------------------------------------------------------
    // Upload & Analysis Dispatch
    // -------------------------------------------------------------
    startAnalyzeBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        const formData = new FormData();
        formData.append('file', selectedFile);

        initiateScanningUI(`Uploading ${selectedFile.name}...`);

        try {
            const response = await fetch('/api/v1/media', {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || 'Upload failed');
            }

            const data = await response.json();
            currentJobId = data.job_id;
            startPollingJob(currentJobId);
        } catch (error) {
            alert(`Analysis dispatch failed: ${error.message}`);
            revertToUploadUI();
        }
    });

    // -------------------------------------------------------------
    // Polling Loop with Holographic Progress
    // -------------------------------------------------------------
    function initiateScanningUI(stepText) {
        uploadCard.classList.add('hidden');
        resultsSection.classList.add('hidden');
        scanningSection.classList.remove('hidden');

        scanStepTitle.textContent = stepText;
        scanStepSubtitle.textContent = 'Allocating Tri-View inference tensors and extracting multi-domain cues...';
        scanProgressBar.style.width = '10%';
        scanPercentText.textContent = '10%';
    }

    function revertToUploadUI() {
        scanningSection.classList.add('hidden');
        resultsSection.classList.add('hidden');
        uploadCard.classList.remove('hidden');
    }

    async function startPollingJob(jobId) {
        const interval = setInterval(async () => {
            try {
                const statusResp = await fetch(`/api/v1/analysis/${jobId}`);
                if (!statusResp.ok) return;

                const statusData = await statusResp.json();
                const progress = statusData.progress || 10;
                scanProgressBar.style.width = `${progress}%`;
                scanPercentText.textContent = `${progress}%`;

                if (statusData.current_step) {
                    scanStepTitle.textContent = statusData.current_step;
                }

                if (statusData.status === 'completed') {
                    clearInterval(interval);
                    fetchFinalResults(jobId);
                } else if (statusData.status === 'failed') {
                    clearInterval(interval);
                    alert(`Forensic analysis failed: ${statusData.error || 'Unknown error'}`);
                    revertToUploadUI();
                }
            } catch (err) {
                console.error('Polling error:', err);
            }
        }, 600);
    }

    async function fetchFinalResults(jobId) {
        try {
            const resp = await fetch(`/api/v1/analysis/${jobId}/result`);
            if (!resp.ok) throw new Error('Could not retrieve results');

            const result = await resp.json();
            latestResultData = result;
            renderResults(result);
        } catch (e) {
            alert(`Error fetching result payload: ${e.message}`);
            revertToUploadUI();
        }
    }

    // -------------------------------------------------------------
    // Results Renderer
    // -------------------------------------------------------------
    function renderResults(res) {
        scanningSection.classList.add('hidden');
        resultsSection.classList.remove('hidden');

        const label = res.label || 'inconclusive';
        const pred = res.prediction || 'Inconclusive';
        const conf = res.confidence_percentage || '0%';

        // 1. Verdict Banner Styling
        verdictBanner.className = 'verdict-banner';
        if (label === 'fake') {
            verdictBanner.classList.add('verdict-fake');
            verdictIcon.textContent = '⚠️';
        } else if (label === 'real') {
            verdictBanner.classList.add('verdict-real');
            verdictIcon.textContent = '✅';
        } else {
            verdictBanner.classList.add('verdict-inconclusive');
            verdictIcon.textContent = '❓';
        }

        verdictClassification.textContent = pred.toUpperCase();
        verdictConfidence.textContent = conf;
        verdictStability.textContent = res.stability ? res.stability.status : 'N/A';
        verdictExplanation.textContent = res.summary_explanation || '';

        // 2. Tri-View Stream Meters
        const analysis = res.analysis || {};
        const sPct = Math.round((analysis.spatial || 0) * 100);
        const fPct = Math.round((analysis.frequency || 0) * 100);
        const tPct = analysis.temporal !== null && analysis.temporal !== undefined ? Math.round(analysis.temporal * 100) : null;

        spatialScoreVal.textContent = `${sPct}%`;
        spatialScoreBar.style.width = `${sPct}%`;
        spatialRiskLabel.textContent = sPct > 60 ? 'High Anomaly' : (sPct < 40 ? 'Natural' : 'Moderate');

        frequencyScoreVal.textContent = `${fPct}%`;
        frequencyScoreBar.style.width = `${fPct}%`;
        frequencyRiskLabel.textContent = fPct > 60 ? 'Synthetic Grid' : (fPct < 40 ? 'Smooth 1/f' : 'Perturbed');

        if (tPct !== null) {
            temporalScoreVal.textContent = `${tPct}%`;
            temporalScoreBar.style.width = `${tPct}%`;
            temporalRiskLabel.textContent = tPct > 60 ? 'High Jitter' : (tPct < 40 ? 'Smooth' : 'Irregular');
        } else {
            temporalScoreVal.textContent = 'N/A';
            temporalScoreBar.style.width = '0%';
            temporalRiskLabel.textContent = 'Single Image';
        }

        // 3. Visual Assets (Heatmap, FFT, Bounding box)
        const vis = res.visualizations || {};
        if (vis.boxed_image) {
            visBoxedImage.src = vis.boxed_image;
        }
        if (vis.heatmap_crop) {
            visHeatmapImage.src = vis.heatmap_crop;
        } else if (vis.top_heatmap) {
            visHeatmapImage.src = vis.top_heatmap;
        }
        if (vis.magnitude_spectrum) {
            visSpectrumImage.src = vis.magnitude_spectrum;
        }

        // Render Radial 1D Chart
        if (vis.radial_profile && vis.radial_profile.length > 0) {
            drawRadialChart(vis.radial_profile);
        }

        // 4. Video Timeline & Suspicious Frames
        const isVideo = res.media_type === 'video';
        if (isVideo && res.evidence && res.evidence.timeline && res.evidence.timeline.length > 0) {
            timelineContainer.classList.remove('hidden');
            noTimelineFallback.classList.add('hidden');
            drawTimelineChart(res.evidence.timeline);
            renderSuspiciousGallery(vis.suspicious_frames || []);
        } else {
            timelineContainer.classList.add('hidden');
            noTimelineFallback.classList.remove('hidden');
        }

        // 5. Stability Verification
        const stab = res.stability || {};
        stabilityStatusTag.textContent = stab.status || 'STABLE';
        stabilityDesc.textContent = stab.recommendation || '';
        stabilityMaxDelta.textContent = `${((stab.max_delta || 0) * 100).toFixed(1)}%`;
        stabilityVariance.textContent = (stab.score_variance || 0).toFixed(4);

        renderStabilityVariants(stab.variants || []);

        // 6. Forensic Findings Checklist
        renderFindings(res.evidence ? res.evidence.key_findings : []);

        // Scroll to results smoothly
        resultsSection.scrollIntoView({ behavior: 'smooth' });
    }

    // -------------------------------------------------------------
    // Canvas Chart Helpers
    // -------------------------------------------------------------
    function drawRadialChart(profile) {
        const ctx = radialChartCanvas.getContext('2d');
        const width = radialChartCanvas.width = radialChartCanvas.parentElement.clientWidth - 40;
        const height = radialChartCanvas.height = 110;

        ctx.clearRect(0, 0, width, height);

        // Draw grid lines
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
        ctx.lineWidth = 1;
        for (let y = 20; y < height; y += 30) {
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(width, y);
            ctx.stroke();
        }

        const minVal = Math.min(...profile);
        const maxVal = Math.max(...profile);
        const range = Math.max(1, maxVal - minVal);

        ctx.beginPath();
        ctx.strokeStyle = '#00f2fe';
        ctx.lineWidth = 2.5;

        profile.forEach((val, i) => {
            const x = (i / (profile.length - 1)) * width;
            const normY = (val - minVal) / range;
            const y = height - 15 - normY * (height - 30);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        });
        ctx.stroke();

        // Area under curve glow
        ctx.lineTo(width, height);
        ctx.lineTo(0, height);
        ctx.fillStyle = 'rgba(0, 242, 254, 0.08)';
        ctx.fill();
    }

    function drawTimelineChart(timeline) {
        const ctx = timelineChartCanvas.getContext('2d');
        const width = timelineChartCanvas.width = timelineChartCanvas.parentElement.clientWidth - 40;
        const height = timelineChartCanvas.height = 120;

        ctx.clearRect(0, 0, width, height);

        // Danger threshold line (0.55)
        const dangerY = height - (0.55 * (height - 30)) - 15;
        ctx.strokeStyle = 'rgba(244, 63, 94, 0.35)';
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(0, dangerY);
        ctx.lineTo(width, dangerY);
        ctx.stroke();
        ctx.setLineDash([]);

        // Anomaly Score Curve
        ctx.beginPath();
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 2.5;

        timeline.forEach((item, i) => {
            const x = (i / (timeline.length - 1)) * width;
            const score = item.composite_score;
            const y = height - (score * (height - 30)) - 15;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        });
        ctx.stroke();

        // Draw points
        timeline.forEach((item, i) => {
            const x = (i / (timeline.length - 1)) * width;
            const score = item.composite_score;
            const y = height - (score * (height - 30)) - 15;

            ctx.beginPath();
            ctx.arc(x, y, score > 0.6 ? 5 : 3, 0, Math.PI * 2);
            ctx.fillStyle = score > 0.6 ? '#f43f5e' : '#38bdf8';
            ctx.fill();
        });
    }

    function renderSuspiciousGallery(frames) {
        suspiciousGallery.innerHTML = '';
        if (frames.length === 0) {
            suspiciousGallery.innerHTML = '<p class="text-center-note">No suspicious frames flagged.</p>';
            return;
        }

        frames.forEach(sf => {
            const card = document.createElement('div');
            card.className = 'suspicious-card';
            card.innerHTML = `
                <div class="suspicious-thumb-box">
                    <img src="${sf.heatmap_b64 || sf.thumbnail_b64}" alt="Suspicious Frame #${sf.frame_index}">
                </div>
                <div class="suspicious-card-body">
                    <div class="suspicious-rank-tag">RANK #${sf.rank} • FRAME #${sf.frame_index} (t=${sf.timestamp_sec}s)</div>
                    <div class="suspicious-score">Composite Anomaly: <strong>${Math.round(sf.composite_score * 100)}%</strong></div>
                    <p class="suspicious-reason">${sf.reason}</p>
                </div>
            `;
            suspiciousGallery.appendChild(card);
        });
    }

    function renderStabilityVariants(variants) {
        variantsGrid.innerHTML = '';
        variants.forEach(v => {
            const card = document.createElement('div');
            card.className = 'variant-card';
            card.innerHTML = `
                <div class="variant-name">${v.variant || v.variant_name}</div>
                <div class="variant-score">${Math.round((v.score || v.composite_score) * 100)}%</div>
                <div class="variant-prediction">Prediction: <strong>${v.prediction}</strong> (${Math.round((v.confidence || 0) * 100)}% conf)</div>
            `;
            variantsGrid.appendChild(card);
        });
    }

    function renderFindings(findings) {
        findingsList.innerHTML = '';
        if (!findings || findings.length === 0) {
            findingsList.innerHTML = '<li class="finding-item">No anomalous findings generated.</li>';
            return;
        }

        findings.forEach(f => {
            const li = document.createElement('li');
            li.className = 'finding-item';
            li.innerHTML = `
                <span class="finding-bullet">🛡️</span>
                <span>${f}</span>
            `;
            findingsList.appendChild(li);
        });
    }

    // -------------------------------------------------------------
    // Reset & Export Handlers
    // -------------------------------------------------------------
    reanalyzeBtn.addEventListener('click', () => {
        resultsSection.classList.add('hidden');
        uploadCard.classList.remove('hidden');
        resetFileInput();
        uploadCard.scrollIntoView({ behavior: 'smooth' });
    });

    downloadReportBtn.addEventListener('click', () => {
        if (!latestResultData) return;

        const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(latestResultData, null, 2));
        const downloadAnchor = document.createElement('a');
        downloadAnchor.setAttribute('href', dataStr);
        downloadAnchor.setAttribute('download', `DeepGuard_Forensics_${currentJobId || 'report'}.json`);
        document.body.appendChild(downloadAnchor);
        downloadAnchor.click();
        downloadAnchor.remove();
    });
});
