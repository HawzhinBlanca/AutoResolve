# Accessibility Audit Plan

To verify AutoResolve meets WCAG 2.1 AA guidelines:

1. **Automated Scans**
   - Run Lighthouse (Chrome DevTools) on the main UI in desktop and mobile modes. Export the report and track issues in the backlog.
   - Execute the axe DevTools browser extension and capture violations.

2. **Keyboard Navigation**
   - Tab through the entire page ensuring focus is visible and actionable elements respond to Enter/Space.
   - Confirm drag-and-drop is accessible via keyboard using the new button behaviour.

3. **Screen Reader Review**
   - Use VoiceOver (macOS) or NVDA (Windows) to confirm landmarks, status updates, progress bar, and logs are announced correctly.
   - Verify server status, processing updates, and errors are conveyed via aria-live regions.

4. **Colour Contrast & Non-colour Indicators**
   - Validate new focus states and stage indicators provide textual/shape cues beyond colour.
   - Use tooling (e.g. Stark, ColorContrast) to confirm contrast ratios meet WCAG AA.

5. **Regression Tracking**
   - Add accessibility checks to CI (e.g. Pa11y or axe-core CLI) for key routes.
   - Record audit outcomes quarterly and remediate within the next sprint.
