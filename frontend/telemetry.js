/**
 * DeepGuard AI client telemetry and error monitoring.
 * Dispatches UI events and unhandled errors when configured.
 * Does not send media files or biometric data.
 */

(function () {
    'use strict';

    // Global configuration container (can be set by server or environment)
    window.DEEPGUARD_CONFIG = window.DEEPGUARD_CONFIG || {
        analyticsId: null, // e.g. 'G-XXXXXXXXXX' or Plausible domain. Set via environment.
        errorDsn: null,    // e.g. Sentry DSN. Set via environment.
        consentRequired: true,
    };

    const CONSENT_KEY = 'deepguard_privacy_consent';

    const Telemetry = {
        hasConsent: function () {
            const consent = localStorage.getItem(CONSENT_KEY);
            return consent === 'granted';
        },

        getConsentStatus: function () {
            return localStorage.getItem(CONSENT_KEY); // 'granted', 'declined', or null
        },

        setConsent: function (granted) {
            const val = granted ? 'granted' : 'declined';
            localStorage.getItem(CONSENT_KEY);
            localStorage.setItem(CONSENT_KEY, val);
            if (granted) {
                this.trackEvent('consent_granted');
            }
        },

        /**
         * Track workflow lifecycle events with privacy filtering
         * Allowed events: 'page_view', 'analysis_started', 'analysis_completed', 'analysis_failed', 'report_downloaded'
         */
        trackEvent: function (eventName, properties) {
            if (window.DEEPGUARD_CONFIG.consentRequired && !this.hasConsent() && eventName !== 'consent_granted') {
                return; // Respect privacy preference
            }

            // Sanitize properties: NEVER allow raw file bytes, base64, or PII
            const safeProps = {};
            if (properties && typeof properties === 'object') {
                for (const key in properties) {
                    if (['media_type', 'file_size_mb', 'duration_sec', 'stability_status', 'verdict'].includes(key)) {
                        safeProps[key] = properties[key];
                    }
                }
            }

            // Dispatch to configured analytics provider if present
            if (window.DEEPGUARD_CONFIG.analyticsId) {
                // If Google Analytics / Gtag exists:
                if (typeof window.gtag === 'function') {
                    window.gtag('event', eventName, safeProps);
                }
                // If Plausible exists:
                if (typeof window.plausible === 'function') {
                    window.plausible(eventName, { props: safeProps });
                }
            }
        },

        /**
         * Production Error Boundary: Safely record error context without exposing secrets or paths
         */
        trackError: function (context, error) {
            const errorMsg = (error && error.message) ? error.message : String(error);
            // Sanitize: strip local disk paths (e.g. C:\ or /home/)
            const sanitizedMsg = errorMsg
                .replace(/[A-Za-z]:\\[^"'\n\r\t]+/g, '[internal_path]')
                .replace(/\/home\/[^"'\n\r\t]+/g, '[internal_path]');

            // If remote monitoring provider is configured (e.g. Sentry):
            if (window.DEEPGUARD_CONFIG.errorDsn && typeof window.Sentry !== 'undefined') {
                window.Sentry.captureMessage(`[${context}] ${sanitizedMsg}`, {
                    level: 'error',
                    extra: { context: context }
                });
            }
        }
    };

    // Attach global unhandled error interceptor to prevent raw stack traces in UI
    window.addEventListener('error', function (event) {
        Telemetry.trackError('window.onerror', event.error || event.message);
    });

    window.addEventListener('unhandledrejection', function (event) {
        Telemetry.trackError('unhandled_promise', event.reason);
    });

    window.DeepGuardTelemetry = Telemetry;
})();
