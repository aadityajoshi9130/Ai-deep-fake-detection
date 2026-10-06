const fs = require('fs');
const http = require('http');

http.get('http://127.0.0.1:8000/api/v1/analysis/fc4a3f3d/result', (res) => {
    let raw = '';
    res.on('data', chunk => raw += chunk);
    res.on('end', () => {
        try {
            const data = JSON.parse(raw);
            console.log('Result parsed successfully.');
            console.log('keys:', Object.keys(data));
            console.log('checks:', data.checks);
            console.log('stability:', data.stability);
            console.log('evidence:', Object.keys(data.evidence || {}));
            console.log('visualizations:', Object.keys(data.visualizations || {}));
        } catch (e) {
            console.error('JSON parse error:', e);
        }
    });
});
