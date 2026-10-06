const http = require('http');

http.get('http://127.0.0.1:8000/api/v1/analysis/fc4a3f3d/result', (res) => {
    let raw = '';
    res.on('data', chunk => raw += chunk);
    res.on('end', () => {
        const result = JSON.parse(raw);
        console.log("Analyzing payload...");

        // Mock all DOM elements used by renderResultData
        const mockEl = () => ({
            textContent: '',
            style: {},
            classList: { add: () => {}, remove: () => {}, contains: () => false },
            setAttribute: () => {},
            querySelector: () => mockEl(),
            appendChild: () => {},
            innerHTML: ''
        });

        const resultMetaSubtitle = mockEl();
        const reportPreviewFileName = mockEl();
        const verdictHeading = mockEl();
        const reportPreviewVerdict = mockEl();
        const subClassContainer = mockEl();
        const subClassText = mockEl();
        const modelConfidenceValue = mockEl();
        const visualCheckBadge = mockEl();
        const visualCheckDesc = mockEl();
        const visualCheckScore = mockEl();
        const patternCheckBadge = mockEl();
        const patternCheckDesc = mockEl();
        const patternCheckScore = mockEl();
        const movementCheckBadge = mockEl();
        const movementCheckDesc = mockEl();
        const movementCheckScore = mockEl();
        const stabilitySummaryStatus = mockEl();
        const stabilityExplanationText = mockEl();
        const stabilitySummaryBadge = mockEl();
        const technicalDetailsGrid = mockEl();
        const evidenceHeatmapImg = mockEl();
        const heatmapEmptyMsg = mockEl();
        const evidenceSpectrumImg = mockEl();
        const spectrumEmptyMsg = mockEl();
        const evidenceCropImg = mockEl();
        const cropEmptyMsg = mockEl();
        const tabVideoFramesBtn = mockEl();
        const suspiciousFramesGallery = mockEl();
        const stabilityVariantsTableBody = mockEl();
        const statMaxDelta = mockEl();
        const statVariance = mockEl();
        const statDiagnostic = mockEl();

        try {
            // Run renderResultData logic
            const displayName = 'test.jpg';
            resultMetaSubtitle.textContent = `File: ${displayName}`;
            const verdict = result.prediction || 'Inconclusive';
            verdictHeading.textContent = verdict;
            reportPreviewVerdict.textContent = verdict;

            if (result.sub_category) {
                subClassContainer.classList.remove('hidden');
                subClassText.textContent = result.sub_category;
            } else {
                subClassContainer.classList.add('hidden');
            }

            modelConfidenceValue.textContent = result.confidence_percentage || (result.confidence ? `${result.confidence}%` : 'N/A');

            const checks = result.checks || {};
            const visCheck = checks.visual || {};
            visualCheckScore.textContent = visCheck.score !== undefined && visCheck.score !== null ? visCheck.score.toFixed(2) : (result.analysis ? result.analysis.spatial.toFixed(2) : 'N/A');

            const patCheck = checks.pattern || {};
            patternCheckScore.textContent = patCheck.score !== undefined && patCheck.score !== null ? patCheck.score.toFixed(2) : (result.analysis ? result.analysis.frequency.toFixed(2) : 'N/A');

            const movCheck = checks.movement || {};
            movementCheckScore.textContent = movCheck.score !== undefined && movCheck.score !== null ? movCheck.score.toFixed(2) : (result.media_type === 'video' && result.analysis ? result.analysis.temporal.toFixed(2) : 'N/A');

            const stability = result.stability || {};
            const stabStatus = stability.status || 'STABLE';
            stabilitySummaryStatus.textContent = stabStatus;

            // Technical details
            const items = [
                { label: 'Raw Fusion Score', val: result.raw_score !== undefined ? result.raw_score.toFixed(4) : 'N/A' },
                { label: 'Face Detector', val: result.technical_details ? result.technical_details.face_detector_used : 'N/A' },
                { label: 'Stability Variance', val: result.stability ? result.stability.score_variance.toFixed(4) : 'N/A' }
            ];

            // Stability variants
            const variants = stability.variants || [];
            variants.forEach((v, idx) => {
                const s = v.score !== undefined ? v.score.toFixed(2) : 'N/A';
            });

            console.log("SUCCESS! renderResultData executed without error!");
        } catch (err) {
            console.error("ERROR in renderResultData:", err);
        }
    });
});
