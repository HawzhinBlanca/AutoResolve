# Dependency Management Playbook

1. **Automated Updates**
   - Dependabot is configured in `.github/dependabot.yml` to open weekly PRs for pip dependencies.
   - Labelled PRs should be reviewed within the sprint and merged after passing CI.

2. **Lock Generation**
   - Use `pip-compile` (pip-tools) to regenerate `requirements/constraints.txt` when dependencies change:
     ```bash
     pip install pip-tools
     pip-compile --generate-hashes --output-file requirements/constraints.txt requirements.txt
     ```
   - Commit the updated constraints file alongside dependency bumps.

3. **Installation**
   - Local/dev installs:
     ```bash
     pip install -r requirements.txt -c requirements/constraints.txt
     ```
   - Production images should do the same to ensure consistent resolution.

4. **Security Scans**
   - Schedule quarterly scans with `pip-audit`:
     ```bash
     pip install pip-audit
     pip-audit -r requirements.txt
     ```
   - Track findings as high-priority issues.

5. **Release Checklist**
   - Before each minor release, regenerate constraints and run `pip-audit`.
   - Review Dependabot backlog to ensure no outstanding critical updates.
