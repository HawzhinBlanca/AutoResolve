pipeline {
    agent any

    options {
        timeout(time: 60, unit: 'MINUTES')
        timestamps()
        buildDiscarder(logRotator(numToKeepStr: '30'))
        disableConcurrentBuilds()
    }

    environment {
        PYTHONPATH = "${WORKSPACE}/src:${PYTHONPATH}"
        CI = 'true'
        VENV = "${WORKSPACE}/.venv"
        PATH = "${WORKSPACE}/.venv/bin:${PATH}"
    }

    stages {
        stage('Setup') {
            steps {
                script {
                    echo "=== Setting up Python environment ==="
                    sh '''
                        python3 -m venv ${VENV}
                        . ${VENV}/bin/activate
                        pip install --upgrade pip
                        pip install -r requirements.txt
                        pip install pytest pytest-benchmark pytest-cov pytest-timeout
                        python --version
                        pytest --version
                    '''
                }
            }
        }

        stage('Run E2E Tests') {
            steps {
                script {
                    echo "=== Running E2E tests with performance tracking ==="
                    sh '''
                        . ${VENV}/bin/activate

                        pytest tests/e2e/ \
                            -v \
                            -m "e2e" \
                            --benchmark-json=metrics.json \
                            --tb=short \
                            --timeout=300 \
                            --junit-xml=junit.xml \
                            2>&1 | tee e2e_output.log

                        test_exit=${PIPESTATUS[0]}
                        echo "E2E_EXIT=$test_exit" > build.env
                        exit $test_exit
                    '''
                }
            }

            post {
                always {
                    junit 'junit.xml'
                    archiveArtifacts artifacts: 'e2e_output.log', allowEmptyArchive: true
                }
            }
        }

        stage('Verify Performance Gates') {
            steps {
                script {
                    echo "=== Verifying performance gates ==="
                    sh '''
                        . ${VENV}/bin/activate

                        if [ -f metrics.json ]; then
                            python scripts/verify_gates.py metrics.json 2>&1 | tee gate_verification.log
                            gate_exit=${PIPESTATUS[0]}

                            if [ $gate_exit -ne 0 ]; then
                                echo "❌ Performance gates FAILED"
                                exit 1
                            else
                                echo "✅ All performance gates PASSED"
                            fi
                        else
                            echo "⚠️ No metrics.json found - cannot verify gates"
                            exit 1
                        fi
                    '''
                }
            }

            post {
                always {
                    archiveArtifacts artifacts: 'gate_verification.log', allowEmptyArchive: true
                }
            }
        }

        stage('Generate Performance Report') {
            steps {
                script {
                    echo "=== Generating performance report ==="
                    sh '''
                        . ${VENV}/bin/activate

                        if [ -f metrics.json ]; then
                            python scripts/generate_performance_report.py metrics.json > performance_report.md

                            echo ""
                            echo "=== Report Summary ==="
                            head -50 performance_report.md
                        else
                            echo "No metrics found - skipping report generation"
                        fi
                    '''
                }
            }

            post {
                always {
                    archiveArtifacts artifacts: 'performance_report.md', allowEmptyArchive: true
                }
            }
        }

        stage('Archive Results') {
            steps {
                script {
                    echo "=== Archiving test results ==="
                    sh '''
                        ls -lah metrics.json || true
                        ls -lah gate_verification.log || true
                        ls -lah performance_report.md || true
                    '''

                    archiveArtifacts artifacts: 'metrics.json', allowEmptyArchive: true
                }
            }
        }

        stage('Store Baseline') {
            when {
                branch 'master'
            }

            steps {
                script {
                    echo "=== Storing performance baseline ==="
                    sh '''
                        if [ -f metrics.json ]; then
                            mkdir -p .github/performance

                            # Store with timestamp
                            timestamp=$(date +%Y%m%d_%H%M%S)
                            cp metrics.json ".github/performance/baseline_${timestamp}.json"

                            # Keep only last 30 baselines
                            cd .github/performance
                            ls -t baseline_*.json 2>/dev/null | tail -n +31 | xargs -r rm
                            cd - || exit 1

                            # Commit if there are changes (optional - requires git config)
                            git config user.email "jenkins@autoresolve.local" || true
                            git config user.name "AutoResolve Jenkins" || true

                            git add .github/performance/ 2>/dev/null || true
                            git commit -m "perf: update performance baselines [Jenkins ${BUILD_NUMBER}]" 2>/dev/null || true
                            git push origin master 2>/dev/null || true
                        fi
                    '''
                }
            }
        }
    }

    post {
        always {
            script {
                echo "=== Pipeline Cleanup ==="

                // Archive all logs
                archiveArtifacts artifacts: '*.log', allowEmptyArchive: true

                // Clean workspace if specified
                // cleanWs()
            }
        }

        success {
            echo "✅ E2E test suite PASSED - All gates verified"

            script {
                if (env.BRANCH_NAME == 'master' || env.BRANCH_NAME == 'main') {
                    echo "Master branch build successful - performance baseline stored"
                }
            }
        }

        failure {
            echo "❌ E2E test suite FAILED"

            script {
                // Optional: Send notifications
                // emailext(
                //     subject: "E2E Tests Failed: ${env.JOB_NAME} #${env.BUILD_NUMBER}",
                //     body: "Performance gates or tests failed. Check Jenkins logs.",
                //     to: "${env.CHANGE_AUTHOR_EMAIL}"
                // )
            }
        }

        unstable {
            echo "⚠️ E2E test suite UNSTABLE - Some gates may have issues"
        }
    }
}
