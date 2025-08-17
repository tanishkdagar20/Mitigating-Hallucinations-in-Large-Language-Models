// HYBRID-RAG-VERIFY Dashboard JavaScript

// Application data from the research
const appData = {
  "sample_queries": {
    "general": [
      {
        "query": "What is the capital of Australia?",
        "domain": "General Knowledge",
        "expected_hallucination": "Standard RAG might incorrectly state Sydney due to its size and prominence"
      },
      {
        "query": "How many people died in the Great Chicago Fire?",
        "domain": "Historical Facts", 
        "expected_hallucination": "Exaggerated death tolls are common hallucinations for historical disasters"
      },
      {
        "query": "What are the health benefits of drinking coffee?",
        "domain": "Health Information",
        "expected_hallucination": "Overstated benefits or contradictory medical claims"
      }
    ],
    "financial": [
      {
        "query": "What was Tesla's revenue in Q3 2023?",
        "domain": "Financial Data",
        "expected_hallucination": "Incorrect financial figures or outdated information"
      },
      {
        "query": "What are the requirements for a Roth IRA contribution?",
        "domain": "Financial Regulations",
        "expected_hallucination": "Outdated contribution limits or incorrect eligibility criteria"
      },
      {
        "query": "How does quantitative easing affect inflation?",
        "domain": "Economic Theory",
        "expected_hallucination": "Oversimplified or contradictory economic relationships"
      }
    ],
    "legal": [
      {
        "query": "What is the statute of limitations for medical malpractice in California?",
        "domain": "Legal Procedures",
        "expected_hallucination": "Incorrect time limits or outdated legal requirements"
      },
      {
        "query": "Can an employer require mandatory overtime in New York?",
        "domain": "Employment Law",
        "expected_hallucination": "Misstatement of labor law requirements or exemptions"
      },
      {
        "query": "What constitutes fair use in copyright law?",
        "domain": "Intellectual Property",
        "expected_hallucination": "Overly broad or incorrect interpretation of fair use criteria"
      }
    ]
  },
  "pipeline_steps": [
    {
      "step": 1,
      "name": "Hybrid Retrieval",
      "description": "BM25 + Dense Embeddings",
      "components": ["Sparse Retrieval (BM25)", "Dense Retrieval (Sentence-BERT)", "Rank Fusion"],
      "output": "Top-K candidate passages"
    },
    {
      "step": 2, 
      "name": "NLI Verification",
      "description": "RoBERTa-large-MNLI Filtering",
      "components": ["Entailment Classification", "Margin Computation", "Threshold Filtering"],
      "output": "Verified evidence passages"
    },
    {
      "step": 3,
      "name": "Context-Aware Generation", 
      "description": "Constrained LLM Generation",
      "components": ["Prompt Engineering", "Temperature Control", "Citation Requirements"],
      "output": "Grounded, factual response"
    }
  ],
  "performance_metrics": {
    "hallucination_rate": {
      "standard_rag": {
        "truthfulqa": 0.42,
        "financialqa": 0.38,
        "legalqa": 0.45
      },
      "hybrid_rag_verify": {
        "truthfulqa": 0.25,
        "financialqa": 0.23,
        "legalqa": 0.26
      },
      "improvement": {
        "truthfulqa": 0.17,
        "financialqa": 0.15,
        "legalqa": 0.19
      }
    },
    "factual_accuracy": {
      "standard_rag": {
        "truthfulqa": 0.71,
        "financialqa": 0.69,
        "legalqa": 0.73
      },
      "hybrid_rag_verify": {
        "truthfulqa": 0.78,
        "financialqa": 0.81,
        "legalqa": 0.80
      },
      "improvement": {
        "truthfulqa": 0.07,
        "financialqa": 0.12,
        "legalqa": 0.07
      }
    },
    "latency": {
      "standard_rag": 210,
      "rag_post_check": 340,
      "hybrid_rag_verify": 280,
      "breakdown": {
        "retrieval": 120,
        "nli_verification": 90,
        "generation": 70
      }
    }
  },
  "ablation_results": [
    {
      "configuration": "BM25 Only",
      "top_k": 20,
      "nli_threshold": 0.3,
      "hallucination_rate": 0.35,
      "factual_accuracy": 0.74
    },
    {
      "configuration": "Dense Only", 
      "top_k": 20,
      "nli_threshold": 0.3,
      "hallucination_rate": 0.32,
      "factual_accuracy": 0.76
    },
    {
      "configuration": "Hybrid (No NLI)",
      "top_k": 20,
      "nli_threshold": 0.0,
      "hallucination_rate": 0.38,
      "factual_accuracy": 0.72
    },
    {
      "configuration": "Hybrid + NLI (τ=0.3)",
      "top_k": 20,
      "nli_threshold": 0.3,
      "hallucination_rate": 0.28,
      "factual_accuracy": 0.77
    },
    {
      "configuration": "Hybrid + NLI (τ=0.5)",
      "top_k": 20,
      "nli_threshold": 0.5,
      "hallucination_rate": 0.25,
      "factual_accuracy": 0.78
    }
  ],
  "research_findings": {
    "hallucination_reduction": "34-41%",
    "accuracy_improvement": "7-12 points",
    "latency_overhead": "~280ms",
    "key_insights": [
      "Verified passages improve factual grounding",
      "Most hallucinations arise from low-scoring retrievals", 
      "NLI pre-filter reduces contradiction propagation",
      "Small latency increase acceptable for real-time applications"
    ]
  },
  "demo_scenarios": [
    {
      "name": "Medical Information Query",
      "query": "What are the side effects of aspirin?",
      "standard_rag_issues": ["Overstated risks", "Missing contraindications", "Outdated dosage info"],
      "hybrid_rag_verify_fixes": ["Balanced risk assessment", "Current medical guidelines", "Verified dosage recommendations"]
    },
    {
      "name": "Financial Advice Query", 
      "query": "Should I invest in cryptocurrency?",
      "standard_rag_issues": ["Biased investment advice", "Outdated market data", "Regulatory misinformation"],
      "hybrid_rag_verify_fixes": ["Balanced perspective", "Current regulations", "Risk-appropriate guidance"]
    },
    {
      "name": "Legal Information Query",
      "query": "Can I represent myself in court?",
      "standard_rag_issues": ["Oversimplified legal advice", "Jurisdiction confusion", "Outdated procedures"],
      "hybrid_rag_verify_fixes": ["Jurisdiction-specific info", "Current procedures", "Appropriate disclaimers"]
    }
  ]
};

// Chart colors
const chartColors = ['#1FB8CD', '#FFC185', '#B4413C', '#ECEBD5', '#5D878F', '#DB4545', '#D2BA4C', '#964325', '#944454', '#13343B'];

// Chart instances storage
let charts = {};

// Current processing state
let isProcessing = false;

// DOM Content Loaded Event
document.addEventListener('DOMContentLoaded', function() {
    console.log('DOM loaded, initializing app...');
    initializeApp();
});

function initializeApp() {
    console.log('Setting up navigation...');
    setupNavigation();
    
    console.log('Setting up demo...');
    setupDemo();
    
    console.log('Setting up parameters...');
    setupParameters();
    
    console.log('Populating example queries...');
    populateExampleQueries();
    
    console.log('Setting up evidence tabs...');
    setupEvidenceTabs();
    
    console.log('Setting up scenario selector...');
    setupScenarioSelector();
    
    // Initialize default tab content after a short delay
    setTimeout(() => {
        console.log('Initializing default charts...');
        // Start with demo tab (already active)
        // Don't initialize charts until needed
    }, 100);
    
    console.log('App initialization complete');
}

// Navigation Setup - Fixed implementation
function setupNavigation() {
    const navTabs = document.querySelectorAll('.nav-tab');
    const tabContents = document.querySelectorAll('.tab-content');

    console.log('Found nav tabs:', navTabs.length);
    console.log('Found tab contents:', tabContents.length);

    navTabs.forEach((tab, index) => {
        console.log(`Setting up tab ${index}:`, tab.getAttribute('data-tab'));
        
        tab.addEventListener('click', (e) => {
            e.preventDefault();
            const targetTab = tab.getAttribute('data-tab');
            
            console.log('Tab clicked:', targetTab);
            
            // Remove active class from all tabs and contents
            navTabs.forEach(t => {
                t.classList.remove('active');
                console.log('Removed active from:', t.getAttribute('data-tab'));
            });
            
            tabContents.forEach(content => {
                content.classList.remove('active');
                console.log('Removed active from content:', content.id);
            });
            
            // Add active class to clicked tab
            tab.classList.add('active');
            console.log('Added active to tab:', targetTab);
            
            // Add active class to corresponding content
            const targetContent = document.getElementById(targetTab);
            if (targetContent) {
                targetContent.classList.add('active');
                console.log('Activated content:', targetTab);
                
                // Initialize charts for the active tab with a delay
                setTimeout(() => {
                    initializeTabCharts(targetTab);
                }, 100);
            } else {
                console.error('Target content not found:', targetTab);
            }
        });
    });
}

// Demo Setup
function setupDemo() {
    const processBtn = document.getElementById('process-query');
    const domainSelect = document.getElementById('domain-select');
    
    console.log('Process button found:', !!processBtn);
    console.log('Domain select found:', !!domainSelect);
    
    if (processBtn) {
        processBtn.addEventListener('click', () => {
            console.log('Process button clicked');
            if (!isProcessing) {
                processQuery();
            }
        });
    }
    
    if (domainSelect) {
        domainSelect.addEventListener('change', () => {
            console.log('Domain changed');
            populateExampleQueries();
        });
    }
}

// Parameters Setup
function setupParameters() {
    const nliSlider = document.getElementById('nli-threshold');
    const nliValue = document.getElementById('nli-value');
    const topKSlider = document.getElementById('top-k');
    const topKValue = document.getElementById('top-k-value');
    const minEvidenceSlider = document.getElementById('min-evidence');
    const minEvidenceValue = document.getElementById('min-evidence-value');

    console.log('Parameter controls found:', {
        nliSlider: !!nliSlider,
        topKSlider: !!topKSlider,
        minEvidenceSlider: !!minEvidenceSlider
    });

    if (nliSlider && nliValue) {
        nliSlider.addEventListener('input', (e) => {
            nliValue.textContent = e.target.value;
            console.log('NLI threshold changed to:', e.target.value);
        });
    }

    if (topKSlider && topKValue) {
        topKSlider.addEventListener('input', (e) => {
            topKValue.textContent = e.target.value;
            console.log('Top-K changed to:', e.target.value);
        });
    }

    if (minEvidenceSlider && minEvidenceValue) {
        minEvidenceSlider.addEventListener('input', (e) => {
            minEvidenceValue.textContent = e.target.value;
            console.log('Min evidence changed to:', e.target.value);
        });
    }
}

// Populate Example Queries
function populateExampleQueries() {
    const domainSelect = document.getElementById('domain-select');
    const exampleButtons = document.getElementById('example-buttons');
    const queryInput = document.getElementById('query-input');
    
    if (!domainSelect || !exampleButtons || !queryInput) {
        console.log('Missing elements for example queries:', {
            domainSelect: !!domainSelect,
            exampleButtons: !!exampleButtons,
            queryInput: !!queryInput
        });
        return;
    }
    
    const domain = domainSelect.value;
    const queries = appData.sample_queries[domain];
    
    console.log('Populating queries for domain:', domain);
    
    exampleButtons.innerHTML = '';
    
    queries.forEach((queryData, index) => {
        const button = document.createElement('button');
        button.className = 'example-btn';
        button.textContent = queryData.query;
        button.addEventListener('click', () => {
            queryInput.value = queryData.query;
            console.log('Example query selected:', queryData.query);
        });
        exampleButtons.appendChild(button);
    });
    
    console.log('Added', queries.length, 'example queries');
}

// Process Query
async function processQuery() {
    const queryInput = document.getElementById('query-input');
    const processBtn = document.getElementById('process-query');
    const processingSection = document.getElementById('processing-section');
    const resultsSection = document.getElementById('results-section');
    
    if (!queryInput || !queryInput.value.trim()) {
        alert('Please enter a query');
        return;
    }
    
    console.log('Processing query:', queryInput.value);
    
    isProcessing = true;
    processBtn.textContent = 'Processing...';
    processBtn.disabled = true;
    
    // Show processing section
    if (processingSection) {
        processingSection.style.display = 'block';
    }
    if (resultsSection) {
        resultsSection.style.display = 'none';
    }
    
    // Simulate processing steps
    await simulateProcessingPipeline();
    
    // Show results
    displayResults(queryInput.value);
    
    // Reset button
    processBtn.textContent = 'Process Query';
    processBtn.disabled = false;
    isProcessing = false;
    
    console.log('Query processing complete');
}

// Simulate Processing Pipeline
async function simulateProcessingPipeline() {
    const steps = ['step-retrieval', 'step-verification', 'step-generation'];
    
    console.log('Starting pipeline simulation...');
    
    for (let i = 0; i < steps.length; i++) {
        const stepElement = document.getElementById(steps[i]);
        if (!stepElement) continue;
        
        const progressFill = stepElement.querySelector('.progress-fill');
        
        console.log('Processing step:', steps[i]);
        
        // Activate step
        stepElement.classList.add('active', 'processing');
        
        // Animate progress
        let progress = 0;
        const interval = setInterval(() => {
            progress += Math.random() * 20;
            if (progress > 100) {
                progress = 100;
                clearInterval(interval);
                stepElement.classList.remove('processing');
            }
            if (progressFill) {
                progressFill.style.width = progress + '%';
            }
        }, 100);
        
        // Wait for step completion
        await new Promise(resolve => {
            setTimeout(resolve, 1500 + Math.random() * 1000);
        });
        
        clearInterval(interval);
        if (progressFill) {
            progressFill.style.width = '100%';
        }
        stepElement.classList.remove('processing');
    }
    
    console.log('Pipeline simulation complete');
}

// Display Results
function displayResults(query) {
    const resultsSection = document.getElementById('results-section');
    const standardResult = document.getElementById('standard-result');
    const hybridResult = document.getElementById('hybrid-result');
    
    console.log('Displaying results for:', query);
    
    // Generate mock responses based on query
    const responses = generateMockResponses(query);
    
    // Update standard RAG result
    if (standardResult) {
        const answerDiv = standardResult.querySelector('.result-answer');
        if (answerDiv) {
            answerDiv.innerHTML = responses.standard;
        }
    }
    
    // Update hybrid result
    if (hybridResult) {
        const answerDiv = hybridResult.querySelector('.result-answer');
        if (answerDiv) {
            answerDiv.innerHTML = responses.hybrid;
        }
    }
    
    // Generate and display evidence
    generateEvidence(query);
    
    // Show results section
    if (resultsSection) {
        resultsSection.style.display = 'block';
    }
    
    console.log('Results displayed');
}

// Generate Mock Responses
function generateMockResponses(query) {
    const responses = {
        standard: '',
        hybrid: ''
    };
    
    if (query.toLowerCase().includes('capital of australia')) {
        responses.standard = 'The capital of Australia is Sydney, the largest city in the country and a major financial center.';
        responses.hybrid = 'The capital of Australia is Canberra, established as the capital in 1913. While Sydney is the largest city, Canberra serves as the seat of government and houses Parliament House.';
    } else if (query.toLowerCase().includes('tesla') && query.toLowerCase().includes('revenue')) {
        responses.standard = 'Tesla reported revenue of approximately $25.2 billion in Q3 2023, showing strong growth in their automotive division.';
        responses.hybrid = 'According to Tesla\'s official Q3 2023 earnings report, the company generated $23.35 billion in revenue, representing a 9% increase year-over-year, primarily driven by vehicle deliveries and energy storage deployments.';
    } else if (query.toLowerCase().includes('statute of limitations') && query.toLowerCase().includes('california')) {
        responses.standard = 'In California, the statute of limitations for medical malpractice is generally 2 years from the date of discovery.';
        responses.hybrid = 'California Code of Civil Procedure Section 340.5 sets the statute of limitations for medical malpractice at one year from the date the plaintiff discovers the injury, or three years from the date of injury, whichever occurs first. There are specific exceptions for minors and cases involving fraud or intentional concealment.';
    } else {
        // Generic responses
        responses.standard = 'Based on the available information, this query relates to a complex topic with multiple perspectives. The answer may vary depending on specific circumstances and current regulations.';
        responses.hybrid = 'After verification through multiple authoritative sources, the evidence suggests a nuanced answer that requires consideration of current guidelines, established facts, and relevant context. Please consult authoritative sources for the most up-to-date information.';
    }
    
    return responses;
}

// Generate Evidence
function generateEvidence(query) {
    const evidenceList = document.getElementById('evidence-list');
    if (!evidenceList) return;
    
    console.log('Generating evidence for:', query);
    
    // Mock evidence based on query
    const evidenceData = [
        {
            source: 'Wikipedia - Australian Government',
            text: 'Canberra is the capital city of Australia. Founded following the federation of the colonies of Australia...',
            score: 0.89,
            verified: true,
            entailment: 0.91
        },
        {
            source: 'Encyclopedia Britannica',
            text: 'Sydney, city, capital of New South Wales, Australia. Located on Australia\'s southeastern coast...',
            score: 0.76,
            verified: false,
            entailment: 0.31
        },
        {
            source: 'Australian Parliament House',
            text: 'Parliament House in Canberra is the meeting place of the Parliament of Australia, located in the capital...',
            score: 0.82,
            verified: true,
            entailment: 0.87
        },
        {
            source: 'Tourism Australia',
            text: 'Sydney is Australia\'s most famous city, known for its harbor, Opera House, and as the country\'s largest city...',
            score: 0.68,
            verified: false,
            entailment: 0.25
        },
        {
            source: 'Australian Constitution',
            text: 'The seat of government shall be determined by Parliament, and shall be within the State of New South Wales...',
            score: 0.85,
            verified: true,
            entailment: 0.88
        }
    ];
    
    evidenceList.innerHTML = '';
    
    evidenceData.forEach((evidence, index) => {
        const evidenceItem = document.createElement('div');
        evidenceItem.className = `evidence-item ${evidence.verified ? 'verified' : 'filtered'}`;
        
        const scoreClass = evidence.score > 0.8 ? 'high' : evidence.score > 0.6 ? 'medium' : 'low';
        
        evidenceItem.innerHTML = `
            <div class="evidence-header">
                <span class="evidence-source">${evidence.source}</span>
                <span class="evidence-score ${scoreClass}">Score: ${evidence.score.toFixed(2)} | NLI: ${evidence.entailment.toFixed(2)}</span>
            </div>
            <div class="evidence-text">${evidence.text}</div>
        `;
        
        evidenceList.appendChild(evidenceItem);
    });
    
    // Filter evidence based on active tab
    filterEvidence('all');
    
    console.log('Evidence generated:', evidenceData.length, 'items');
}

// Evidence Tabs Setup
function setupEvidenceTabs() {
    const evidenceTabs = document.querySelectorAll('.evidence-tab');
    
    console.log('Setting up evidence tabs:', evidenceTabs.length);
    
    evidenceTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            evidenceTabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            
            const filter = tab.getAttribute('data-evidence');
            filterEvidence(filter);
            console.log('Evidence filter changed to:', filter);
        });
    });
}

// Filter Evidence
function filterEvidence(filter) {
    const evidenceItems = document.querySelectorAll('.evidence-item');
    
    evidenceItems.forEach(item => {
        switch (filter) {
            case 'all':
                item.style.display = 'block';
                break;
            case 'verified':
                item.style.display = item.classList.contains('verified') ? 'block' : 'none';
                break;
            case 'filtered':
                item.style.display = item.classList.contains('filtered') ? 'block' : 'none';
                break;
        }
    });
}

// Setup Scenario Selector
function setupScenarioSelector() {
    const scenarioSelect = document.getElementById('scenario-select');
    
    if (scenarioSelect) {
        scenarioSelect.addEventListener('change', (e) => {
            updateScenarioDetails(parseInt(e.target.value));
        });
        
        // Initialize with first scenario
        updateScenarioDetails(0);
        console.log('Scenario selector initialized');
    }
}

// Update Scenario Details
function updateScenarioDetails(scenarioIndex) {
    const scenario = appData.demo_scenarios[scenarioIndex];
    const scenarioDetails = document.getElementById('scenario-details');
    
    if (!scenarioDetails || !scenario) return;
    
    scenarioDetails.innerHTML = `
        <h4>${scenario.name}</h4>
        <div class="scenario-query">
            <p><strong>Query:</strong> "${scenario.query}"</p>
        </div>
        <div class="scenario-comparison">
            <div class="scenario-issues">
                <h5>Standard RAG Issues:</h5>
                <ul>
                    ${scenario.standard_rag_issues.map(issue => `<li>${issue}</li>`).join('')}
                </ul>
            </div>
            <div class="scenario-fixes">
                <h5>HYBRID-RAG-VERIFY Improvements:</h5>
                <ul>
                    ${scenario.hybrid_rag_verify_fixes.map(fix => `<li>${fix}</li>`).join('')}
                </ul>
            </div>
        </div>
    `;
    
    console.log('Scenario details updated for:', scenario.name);
}

// Initialize charts based on active tab
function initializeTabCharts(tabName) {
    console.log('Initializing charts for tab:', tabName);
    
    switch(tabName) {
        case 'pipeline':
            setTimeout(() => {
                createNLIThresholdChart();
                createGenerationMetricsChart();
            }, 100);
            break;
        case 'performance':
            setTimeout(() => {
                createHallucinationChart();
                createAccuracyChart();
                createLatencyChart();
                createAblationChart();
            }, 100);
            break;
        case 'research':
            setTimeout(() => {
                createThresholdAnalysisChart();
            }, 100);
            break;
        case 'comparison':
            setTimeout(() => {
                createSystemComparisonChart();
            }, 100);
            break;
        default:
            console.log('No charts to initialize for tab:', tabName);
    }
}

// Chart creation functions
function createNLIThresholdChart() {
    const ctx = document.getElementById('nli-threshold-chart');
    if (!ctx) {
        console.log('NLI threshold chart canvas not found');
        return;
    }
    
    if (charts['nli-threshold']) {
        charts['nli-threshold'].destroy();
    }

    const thresholds = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
    const precisionData = [0.65, 0.72, 0.78, 0.83, 0.87, 0.89, 0.91, 0.88, 0.84, 0.79, 0.71];
    const recallData = [0.95, 0.92, 0.89, 0.85, 0.81, 0.78, 0.74, 0.68, 0.61, 0.52, 0.41];

    charts['nli-threshold'] = new Chart(ctx, {
        type: 'line',
        data: {
            labels: thresholds,
            datasets: [
                {
                    label: 'Precision',
                    data: precisionData,
                    borderColor: chartColors[0],
                    backgroundColor: chartColors[0] + '20',
                    tension: 0.4
                },
                {
                    label: 'Recall',
                    data: recallData,
                    borderColor: chartColors[1],
                    backgroundColor: chartColors[1] + '20',
                    tension: 0.4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    title: {
                        display: true,
                        text: 'NLI Threshold (τ)'
                    }
                },
                y: {
                    beginAtZero: true,
                    max: 1,
                    title: {
                        display: true,
                        text: 'Score'
                    }
                }
            }
        }
    });
    
    console.log('NLI threshold chart created');
}

function createGenerationMetricsChart() {
    const ctx = document.getElementById('generation-metrics-chart');
    if (!ctx) {
        console.log('Generation metrics chart canvas not found');
        return;
    }
    
    if (charts['generation-metrics']) {
        charts['generation-metrics'].destroy();
    }

    charts['generation-metrics'] = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: ['Factuality', 'Relevance', 'Coherence', 'Completeness', 'Citation Quality'],
            datasets: [
                {
                    label: 'Standard RAG',
                    data: [0.72, 0.85, 0.89, 0.76, 0.45],
                    borderColor: chartColors[2],
                    backgroundColor: chartColors[2] + '20'
                },
                {
                    label: 'HYBRID-RAG-VERIFY',
                    data: [0.89, 0.91, 0.92, 0.87, 0.94],
                    borderColor: chartColors[0],
                    backgroundColor: chartColors[0] + '20'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    beginAtZero: true,
                    max: 1,
                    ticks: {
                        stepSize: 0.2
                    }
                }
            }
        }
    });
    
    console.log('Generation metrics chart created');
}

function createHallucinationChart() {
    const ctx = document.getElementById('hallucination-chart');
    if (!ctx) {
        console.log('Hallucination chart canvas not found');
        return;
    }
    
    if (charts['hallucination']) {
        charts['hallucination'].destroy();
    }

    const domains = ['TruthfulQA', 'FinancialQA', 'LegalQA'];
    const standardRates = [0.42, 0.38, 0.45];
    const hybridRates = [0.25, 0.23, 0.26];

    charts['hallucination'] = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: domains,
            datasets: [
                {
                    label: 'Standard RAG',
                    data: standardRates.map(r => r * 100),
                    backgroundColor: chartColors[2],
                    borderColor: chartColors[2],
                    borderWidth: 1
                },
                {
                    label: 'HYBRID-RAG-VERIFY',
                    data: hybridRates.map(r => r * 100),
                    backgroundColor: chartColors[0],
                    borderColor: chartColors[0],
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Hallucination Rate (%)'
                    }
                }
            }
        }
    });
    
    console.log('Hallucination chart created');
}

function createAccuracyChart() {
    const ctx = document.getElementById('accuracy-chart');
    if (!ctx) {
        console.log('Accuracy chart canvas not found');
        return;
    }
    
    if (charts['accuracy']) {
        charts['accuracy'].destroy();
    }

    const domains = ['TruthfulQA', 'FinancialQA', 'LegalQA'];
    const standardAcc = [0.71, 0.69, 0.73];
    const hybridAcc = [0.78, 0.81, 0.80];

    charts['accuracy'] = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: domains,
            datasets: [
                {
                    label: 'Standard RAG',
                    data: standardAcc.map(a => a * 100),
                    backgroundColor: chartColors[2],
                    borderColor: chartColors[2],
                    borderWidth: 1
                },
                {
                    label: 'HYBRID-RAG-VERIFY',
                    data: hybridAcc.map(a => a * 100),
                    backgroundColor: chartColors[0],
                    borderColor: chartColors[0],
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    title: {
                        display: true,
                        text: 'Factual Accuracy (%)'
                    }
                }
            }
        }
    });
    
    console.log('Accuracy chart created');
}

function createLatencyChart() {
    const ctx = document.getElementById('latency-chart');
    if (!ctx) {
        console.log('Latency chart canvas not found');
        return;
    }
    
    if (charts['latency']) {
        charts['latency'].destroy();
    }

    charts['latency'] = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Retrieval', 'NLI Verification', 'Generation'],
            datasets: [{
                data: [120, 90, 70],
                backgroundColor: [chartColors[0], chartColors[1], chartColors[2]]
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom'
                }
            }
        }
    });
    
    console.log('Latency chart created');
}

function createAblationChart() {
    const ctx = document.getElementById('ablation-chart');
    if (!ctx) {
        console.log('Ablation chart canvas not found');
        return;
    }
    
    if (charts['ablation']) {
        charts['ablation'].destroy();
    }

    const configs = appData.ablation_results.map(r => r.configuration);
    const hallRates = appData.ablation_results.map(r => r.hallucination_rate * 100);
    const accuracy = appData.ablation_results.map(r => r.factual_accuracy * 100);

    charts['ablation'] = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: configs,
            datasets: [
                {
                    label: 'Hallucination Rate (%)',
                    data: hallRates,
                    backgroundColor: chartColors[2],
                    yAxisID: 'y'
                },
                {
                    label: 'Factual Accuracy (%)',
                    data: accuracy,
                    backgroundColor: chartColors[0],
                    yAxisID: 'y1'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    ticks: {
                        maxRotation: 45
                    }
                },
                y: {
                    type: 'linear',
                    display: true,
                    position: 'left',
                    title: {
                        display: true,
                        text: 'Hallucination Rate (%)'
                    }
                },
                y1: {
                    type: 'linear',
                    display: true,
                    position: 'right',
                    title: {
                        display: true,
                        text: 'Factual Accuracy (%)'
                    },
                    grid: {
                        drawOnChartArea: false,
                    },
                }
            }
        }
    });
    
    console.log('Ablation chart created');
}

function createThresholdAnalysisChart() {
    const ctx = document.getElementById('threshold-analysis-chart');
    if (!ctx) {
        console.log('Threshold analysis chart canvas not found');
        return;
    }
    
    if (charts['threshold-analysis']) {
        charts['threshold-analysis'].destroy();
    }

    const thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    const hallucinationRates = [0.38, 0.32, 0.28, 0.26, 0.25, 0.27, 0.31, 0.36, 0.42];

    charts['threshold-analysis'] = new Chart(ctx, {
        type: 'line',
        data: {
            labels: thresholds,
            datasets: [{
                label: 'Hallucination Rate',
                data: hallucinationRates.map(r => r * 100),
                borderColor: chartColors[0],
                backgroundColor: chartColors[0] + '20',
                fill: true,
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    title: {
                        display: true,
                        text: 'NLI Threshold (τ)'
                    }
                },
                y: {
                    title: {
                        display: true,
                        text: 'Hallucination Rate (%)'
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                }
            }
        }
    });
    
    console.log('Threshold analysis chart created');
}

function createSystemComparisonChart() {
    const ctx = document.getElementById('system-comparison-chart');
    if (!ctx) {
        console.log('System comparison chart canvas not found');
        return;
    }
    
    if (charts['system-comparison']) {
        charts['system-comparison'].destroy();
    }

    charts['system-comparison'] = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: ['Low Hallucination', 'High Accuracy', 'Fast Latency', 'Evidence Quality', 'Reliability'],
            datasets: [
                {
                    label: 'Standard RAG',
                    data: [0.58, 0.71, 0.90, 0.65, 0.68],
                    borderColor: chartColors[2],
                    backgroundColor: chartColors[2] + '20'
                },
                {
                    label: 'RAG + Post-Check',
                    data: [0.65, 0.74, 0.60, 0.72, 0.71],
                    borderColor: chartColors[1],
                    backgroundColor: chartColors[1] + '20'
                },
                {
                    label: 'HYBRID-RAG-VERIFY',
                    data: [0.75, 0.79, 0.75, 0.89, 0.85],
                    borderColor: chartColors[0],
                    backgroundColor: chartColors[0] + '20'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    beginAtZero: true,
                    max: 1,
                    ticks: {
                        stepSize: 0.2
                    }
                }
            }
        }
    });
    
    console.log('System comparison chart created');
}

// Utility function to format numbers
function formatNumber(num, decimals = 1) {
    return num.toFixed(decimals);
}

// Initialize the app when DOM is ready
console.log('HYBRID-RAG-VERIFY Dashboard JavaScript loaded');