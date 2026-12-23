pipeline {
    agent any

    stages {
        stage('Install & Syntax Check') {
            steps {
                sh 'python -m py_compile app/main.py app/cache.py app/llm.py app/config.py'
            }
        }

        stage('Run Cache Quality Gate (Pytest)') {
            steps {
                sh 'pytest tests/test_cache.py -v'
            }
        }

        stage('Build Docker Image') {
            steps {
                sh 'docker compose build'
            }
        }
    }
}