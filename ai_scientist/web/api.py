import asyncio
import os
import threading
import traceback
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from loguru import logger

from ai_scientist.config import settings
from ai_scientist.core.models import SearchStatus, TaskType
from ai_scientist.scheduler import (
    ExperimentManager,
    get_manager,
    shutdown_manager,
    SearchAlgorithm,
    ExperimentPriority
)


class CreateExperimentRequest(BaseModel):
    task_type: str
    task_name: str
    benchmark_type: Optional[str] = None
    benchmark_code: Optional[str] = None
    search_algorithm: str = "mcts"
    max_iterations: int = 50
    max_candidates_per_iteration: int = 3
    maximize: bool = True
    target_metric: str = "score"
    priority: str = "normal"


class ExperimentResponse(BaseModel):
    id: str
    task_name: str
    task_type: str
    status: str
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    iteration_count: int = 0
    best_score: Optional[float] = None


class ProgressResponse(BaseModel):
    experiment_id: str
    status: str
    current_iteration: int
    total_iterations: int
    progress_percent: float
    candidates_generated: int
    candidates_evaluated: int
    candidates_failed: int
    best_score: Optional[float]
    current_phase: str
    last_update: str


status_updates: Dict[str, List[Dict[str, Any]]] = {}
status_lock = threading.Lock()


def on_status_change(exp_id: str, status: SearchStatus):
    with status_lock:
        if exp_id not in status_updates:
            status_updates[exp_id] = []
        status_updates[exp_id].append({
            "status": status.value,
            "timestamp": datetime.now().isoformat()
        })
    logger.info(f"Experiment {exp_id} status changed to: {status.value}")


def on_iteration_update(exp_id: str, iter_result: Any):
    with status_lock:
        if exp_id not in status_updates:
            status_updates[exp_id] = []
        status_updates[exp_id].append({
            "type": "iteration",
            "iteration": iter_result.iteration,
            "best_score": iter_result.best_score,
            "timestamp": datetime.now().isoformat()
        })


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("AI Scientist Web API starting up...")
    
    if not settings.has_openai_api_key:
        logger.warning("=" * 60)
        logger.warning("WARNING: OPENAI_API_KEY not configured!")
        logger.warning("Please copy .env.example to .env and set your API key.")
        logger.warning("=" * 60)
    else:
        logger.info(f"OpenAI API configured with model: {settings.OPENAI_MODEL}")
    
    try:
        manager = get_manager(max_concurrent=2)
        manager.add_status_callback(on_status_change)
        manager.add_iteration_callback(on_iteration_update)
        logger.info("ExperimentManager initialized and started")
    except Exception as e:
        logger.error(f"Failed to initialize ExperimentManager: {e}")
        logger.error(traceback.format_exc())
    
    yield
    
    logger.info("AI Scientist Web API shutting down...")
    try:
        shutdown_manager()
        logger.info("ExperimentManager shutdown complete")
    except Exception as e:
        logger.error(f"Shutdown error: {e}")
    
    logger.info("=" * 60)


app = FastAPI(
    title="AI Scientist API",
    description="AI-driven algorithm discovery and optimization system using LLM + Tree Search",
    version="0.2.0",
    lifespan=lifespan
)

templates: Optional[Jinja2Templates] = None
try:
    templates_dir = os.path.join(os.path.dirname(__file__), "templates")
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    
    if os.path.exists(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")
    
    if os.path.exists(templates_dir):
        templates = Jinja2Templates(directory=templates_dir)
except Exception as e:
    logger.warning(f"Failed to setup templates/static: {e}")
    templates = None


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    if templates and os.path.exists(os.path.join(os.path.dirname(__file__), "templates", "index.html")):
        return templates.TemplateResponse("index.html", {"request": request})
    
    return HTMLResponse(content=build_main_page())


def build_main_page() -> str:
    return '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Scientist - LLM + Tree Search Algorithm Discovery</title>
    <style>
        :root {
            --primary: #3b82f6;
            --primary-dark: #2563eb;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
            --gray: #6b7280;
            --light: #f3f4f6;
            --dark: #1f2937;
        }
        
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
        }
        
        .header {
            text-align: center;
            color: white;
            padding: 30px 0;
        }
        
        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        
        .header p {
            font-size: 1.1rem;
            opacity: 0.9;
        }
        
        .card {
            background: white;
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.1);
        }
        
        .card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
            padding-bottom: 15px;
            border-bottom: 1px solid var(--light);
        }
        
        .card-header h2 {
            color: var(--dark);
            font-size: 1.3rem;
        }
        
        .btn {
            padding: 10px 20px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 0.95rem;
            font-weight: 600;
            transition: all 0.2s;
        }
        
        .btn-primary {
            background: var(--primary);
            color: white;
        }
        
        .btn-primary:hover {
            background: var(--primary-dark);
            transform: translateY(-1px);
        }
        
        .btn-success {
            background: var(--success);
            color: white;
        }
        
        .btn-danger {
            background: var(--danger);
            color: white;
        }
        
        .btn-secondary {
            background: var(--light);
            color: var(--dark);
        }
        
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 20px;
        }
        
        .form-group {
            display: flex;
            flex-direction: column;
        }
        
        .form-group label {
            font-weight: 600;
            color: var(--dark);
            margin-bottom: 6px;
            font-size: 0.9rem;
        }
        
        .form-group input,
        .form-group select,
        .form-group textarea {
            padding: 12px 14px;
            border: 2px solid var(--light);
            border-radius: 8px;
            font-size: 0.95rem;
            transition: border-color 0.2s;
        }
        
        .form-group input:focus,
        .form-group select:focus,
        .form-group textarea:focus {
            outline: none;
            border-color: var(--primary);
        }
        
        .form-group textarea {
            resize: vertical;
            min-height: 120px;
            font-family: 'Courier New', monospace;
            font-size: 0.85rem;
        }
        
        .status-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        
        .status-pending { background: #fef3c7; color: #92400e; }
        .status-running { background: #dbeafe; color: #1e40af; }
        .status-completed { background: #d1fae5; color: #065f46; }
        .status-failed { background: #fee2e2; color: #991b1b; }
        
        table {
            width: 100%;
            border-collapse: collapse;
        }
        
        th, td {
            padding: 12px 16px;
            text-align: left;
            border-bottom: 1px solid var(--light);
        }
        
        th {
            background: var(--light);
            font-weight: 600;
            color: var(--dark);
        }
        
        tr:hover {
            background: #f9fafb;
        }
        
        .progress-bar {
            height: 8px;
            background: var(--light);
            border-radius: 4px;
            overflow: hidden;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, var(--primary), var(--success));
            border-radius: 4px;
            transition: width 0.3s ease;
        }
        
        .code-block {
            background: #1e1e1e;
            color: #d4d4d4;
            padding: 16px;
            border-radius: 8px;
            font-family: 'Courier New', monospace;
            font-size: 0.85rem;
            overflow-x: auto;
            max-height: 400px;
            overflow-y: auto;
        }
        
        .empty-state {
            text-align: center;
            padding: 40px;
            color: var(--gray);
        }
        
        .empty-state svg {
            width: 80px;
            height: 80px;
            margin-bottom: 16px;
            opacity: 0.5;
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 20px;
        }
        
        .stat-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 12px;
        }
        
        .stat-card h3 {
            font-size: 2rem;
            margin-bottom: 4px;
        }
        
        .stat-card p {
            opacity: 0.8;
            font-size: 0.9rem;
        }
        
        .tabs {
            display: flex;
            gap: 8px;
            margin-bottom: 20px;
            border-bottom: 2px solid var(--light);
        }
        
        .tab {
            padding: 10px 20px;
            cursor: pointer;
            border: none;
            background: none;
            font-weight: 600;
            color: var(--gray);
            border-bottom: 2px solid transparent;
            margin-bottom: -2px;
            transition: all 0.2s;
        }
        
        .tab.active {
            color: var(--primary);
            border-bottom-color: var(--primary);
        }
        
        .tab-content {
            display: none;
        }
        
        .tab-content.active {
            display: block;
        }
        
        .modal {
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: rgba(0,0,0,0.5);
            z-index: 1000;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        
        .modal.active {
            display: flex;
        }
        
        .modal-content {
            background: white;
            border-radius: 16px;
            max-width: 1000px;
            max-height: 90vh;
            overflow-y: auto;
            width: 100%;
        }
        
        .modal-header {
            padding: 20px 24px;
            border-bottom: 1px solid var(--light);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .modal-body {
            padding: 24px;
        }
        
        .close-btn {
            background: none;
            border: none;
            font-size: 1.5rem;
            cursor: pointer;
            color: var(--gray);
        }
        
        .chart-container {
            height: 200px;
            background: var(--light);
            border-radius: 8px;
            padding: 20px;
            display: flex;
            align-items: flex-end;
            gap: 4px;
        }
        
        .chart-bar {
            flex: 1;
            background: linear-gradient(to top, var(--primary), var(--success));
            border-radius: 4px 4px 0 0;
            min-height: 4px;
            transition: height 0.3s ease;
        }
        
        .hidden {
            display: none !important;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🤖 AI Scientist</h1>
            <p>AI-driven algorithm discovery and optimization using LLM + Tree Search</p>
        </div>
        
        <div class="stats-grid" id="statsGrid">
            <div class="stat-card">
                <h3 id="totalExperiments">0</h3>
                <p>Total Experiments</p>
            </div>
            <div class="stat-card">
                <h3 id="runningExperiments">0</h3>
                <p>Running</p>
            </div>
            <div class="stat-card">
                <h3 id="completedExperiments">0</h3>
                <p>Completed</p>
            </div>
            <div class="stat-card">
                <h3 id="failedExperiments">0</h3>
                <p>Failed</p>
            </div>
        </div>
        
        <div class="card">
            <div class="card-header">
                <h2>⚡ Create New Experiment</h2>
            </div>
            
            <div class="tabs">
                <button class="tab active" onclick="switchTab('basic')">Basic</button>
                <button class="tab" onclick="switchTab('advanced')">Advanced</button>
                <button class="tab" onclick="switchTab('custom')">Custom Code</button>
            </div>
            
            <form id="createForm">
                <div id="tab-basic" class="tab-content active">
                    <div class="form-grid">
                        <div class="form-group">
                            <label>Experiment Name</label>
                            <input type="text" id="taskName" placeholder="e.g., Time Series Optimization" required>
                        </div>
                        <div class="form-group">
                            <label>Task Type</label>
                            <select id="taskType">
                                <option value="time_series">Time Series Prediction</option>
                                <option value="combinatorial_optimization">Combinatorial Optimization</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label>Benchmark Algorithm</label>
                            <select id="benchmarkType">
                                <option value="moving_average">Moving Average (Time Series)</option>
                                <option value="exponential_smoothing">Exponential Smoothing (Time Series)</option>
                                <option value="holt">Holt Linear Trend (Time Series)</option>
                                <option value="tsp">Traveling Salesman Problem (Optimization)</option>
                                <option value="knapsack">Knapsack Problem (Optimization)</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label>Search Algorithm</label>
                            <select id="searchAlgorithm">
                                <option value="mcts">MCTS (Monte Carlo Tree Search)</option>
                                <option value="beam_search">Beam Search</option>
                            </select>
                        </div>
                    </div>
                </div>
                
                <div id="tab-advanced" class="tab-content">
                    <div class="form-grid">
                        <div class="form-group">
                            <label>Max Iterations</label>
                            <input type="number" id="maxIterations" value="50" min="1" max="1000">
                        </div>
                        <div class="form-group">
                            <label>Candidates per Iteration</label>
                            <input type="number" id="candidatesPerIteration" value="3" min="1" max="20">
                        </div>
                        <div class="form-group">
                            <label>Priority</label>
                            <select id="priority">
                                <option value="low">Low</option>
                                <option value="normal" selected>Normal</option>
                                <option value="high">High</option>
                                <option value="critical">Critical</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label>Objective</label>
                            <select id="maximize">
                                <option value="true" selected>Maximize Score</option>
                                <option value="false">Minimize Score</option>
                            </select>
                        </div>
                    </div>
                </div>
                
                <div id="tab-custom" class="tab-content">
                    <div class="form-group">
                        <label>Custom Benchmark Code (Python)</label>
                        <textarea id="benchmarkCode" placeholder="# Your Python code here
# Must define run_experiment() function that returns dict with 'score' key

def run_experiment():
    # Your algorithm here
    return {'score': 0.95, 'accuracy': 0.95}"></textarea>
                        <p style="font-size: 0.85rem; color: var(--gray); margin-top: 8px;">
                            Code must define a <code>run_experiment()</code> function that returns a dict with at least a 'score' key.
                        </p>
                    </div>
                </div>
                
                <div style="margin-top: 20px;">
                    <button type="submit" class="btn btn-primary" style="font-size: 1.1rem; padding: 14px 32px;">
                        🚀 Create & Run Experiment
                    </button>
                </div>
            </form>
        </div>
        
        <div class="card">
            <div class="card-header">
                <h2>📊 Experiments</h2>
                <button class="btn btn-secondary" onclick="refreshExperiments()">
                    🔄 Refresh
                </button>
            </div>
            
            <div id="experimentsList">
                <div class="empty-state">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2"/>
                        <path d="M9 3h6v4H9zM16 13H8M16 17H8M10 9h.01M14 9h.01"/>
                    </svg>
                    <p>No experiments yet. Create one above!</p>
                </div>
            </div>
        </div>
    </div>
    
    <div class="modal" id="detailModal">
        <div class="modal-content">
            <div class="modal-header">
                <h2 id="modalTitle">Experiment Details</h2>
                <button class="close-btn" onclick="closeModal()">&times;</button>
            </div>
            <div class="modal-body" id="modalBody">
            </div>
        </div>
    </div>
    
    <script>
        let experimentsData = [];
        
        function switchTab(tabName) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            
            document.querySelector(`[onclick="switchTab('${tabName}')"]`).classList.add('active');
            document.getElementById(`tab-${tabName}`).classList.add('active');
        }
        
        async function refreshExperiments() {
            try {
                const response = await fetch('/api/experiments');
                experimentsData = await response.json();
                renderExperiments();
                updateStats();
            } catch (error) {
                console.error('Failed to refresh experiments:', error);
            }
        }
        
        function updateStats() {
            const total = experimentsData.length;
            const running = experimentsData.filter(e => e.status === 'running').length;
            const completed = experimentsData.filter(e => e.status === 'completed').length;
            const failed = experimentsData.filter(e => e.status === 'failed').length;
            
            document.getElementById('totalExperiments').textContent = total;
            document.getElementById('runningExperiments').textContent = running;
            document.getElementById('completedExperiments').textContent = completed;
            document.getElementById('failedExperiments').textContent = failed;
        }
        
        function renderExperiments() {
            const container = document.getElementById('experimentsList');
            
            if (experimentsData.length === 0) {
                container.innerHTML = `
                    <div class="empty-state">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                            <path d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2"/>
                            <path d="M9 3h6v4H9zM16 13H8M16 17H8M10 9h.01M14 9h.01"/>
                        </svg>
                        <p>No experiments yet. Create one above!</p>
                    </div>
                `;
                return;
            }
            
            let html = `
                <table>
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Name</th>
                            <th>Type</th>
                            <th>Status</th>
                            <th>Progress</th>
                            <th>Best Score</th>
                            <th>Created</th>
                            <th>Actions</th>
                        </tr>
                    </thead>
                    <tbody>
            `;
            
            experimentsData.forEach(exp => {
                const progressPercent = exp.current_iteration && exp.total_iterations 
                    ? Math.round((exp.current_iteration / exp.total_iterations) * 100)
                    : 0;
                
                html += `
                    <tr>
                        <td><code style="background: var(--light); padding: 2px 8px; border-radius: 4px;">${exp.id}</code></td>
                        <td><strong>${exp.task_name}</strong></td>
                        <td>${exp.task_type.replace('_', ' ')}</td>
                        <td><span class="status-badge status-${exp.status}">${exp.status}</span></td>
                        <td style="min-width: 150px;">
                            <div style="display: flex; align-items: center; gap: 8px;">
                                <div class="progress-bar" style="flex: 1;">
                                    <div class="progress-fill" style="width: ${progressPercent}%;"></div>
                                </div>
                                <span style="font-size: 0.85rem; color: var(--gray);">${progressPercent}%</span>
                            </div>
                            ${exp.status === 'running' ? `<div style="font-size: 0.8rem; color: var(--primary); margin-top: 4px;">${exp.current_phase || '...'}</div>` : ''}
                        </td>
                        <td>
                            ${exp.best_score !== null ? exp.best_score.toFixed(4) : '-'}
                        </td>
                        <td style="font-size: 0.85rem; color: var(--gray);">
                            ${new Date(exp.created_at).toLocaleString()}
                        </td>
                        <td>
                            <button class="btn btn-secondary" style="padding: 6px 12px; font-size: 0.85rem;"
                                    onclick="viewExperiment('${exp.id}')">
                                View
                            </button>
                            ${exp.status === 'running' || exp.status === 'pending' ? `
                                <button class="btn btn-danger" style="padding: 6px 12px; font-size: 0.85rem; margin-left: 4px;"
                                        onclick="stopExperiment('${exp.id}')">
                                    Stop
                                </button>
                            ` : ''}
                        </td>
                    </tr>
                `;
            });
            
            html += `
                    </tbody>
                </table>
            `;
            
            container.innerHTML = html;
        }
        
        async function viewExperiment(expId) {
            try {
                const response = await fetch(`/api/experiments/${expId}`);
                const exp = await response.json();
                
                const modal = document.getElementById('detailModal');
                const title = document.getElementById('modalTitle');
                const body = document.getElementById('modalBody');
                
                title.textContent = `Experiment: ${exp.task_name} (${exp.id})`;
                
                let html = `
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px;">
                        <div>
                            <strong>Status:</strong> 
                            <span class="status-badge status-${exp.status}">${exp.status}</span>
                        </div>
                        <div><strong>Type:</strong> ${exp.task_type.replace('_', ' ')}</div>
                        <div><strong>Iterations:</strong> ${exp.iteration_count}</div>
                        <div><strong>Best Score:</strong> ${exp.best_score !== null ? exp.best_score.toFixed(4) : '-'}</div>
                    </div>
                `;
                
                if (exp.error) {
                    html += `
                        <div style="background: #fee2e2; color: #991b1b; padding: 16px; border-radius: 8px; margin-bottom: 24px;">
                            <strong>Error:</strong> ${exp.error}
                        </div>
                    `;
                }
                
                if (exp.progress) {
                    const progressPercent = exp.progress.progress_percent || 0;
                    html += `
                        <div style="margin-bottom: 24px;">
                            <h4 style="margin-bottom: 12px;">Progress</h4>
                            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 12px;">
                                <div class="progress-bar" style="flex: 1; height: 12px;">
                                    <div class="progress-fill" style="width: ${progressPercent}%;"></div>
                                </div>
                                <span style="font-weight: 600;">${progressPercent.toFixed(1)}%</span>
                            </div>
                            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; font-size: 0.9rem;">
                                <div>Generated: <strong>${exp.progress.candidates_generated}</strong></div>
                                <div>Evaluated: <strong>${exp.progress.candidates_evaluated}</strong></div>
                                <div>Failed: <strong>${exp.progress.candidates_failed}</strong></div>
                                <div>Phase: <strong>${exp.progress.current_phase || '-'}</strong></div>
                            </div>
                        </div>
                    `;
                }
                
                if (exp.iterations && exp.iterations.length > 0) {
                    html += `
                        <div style="margin-bottom: 24px;">
                            <h4 style="margin-bottom: 12px;">Score History</h4>
                            <div class="chart-container">
                    `;
                    
                    const scores = exp.iterations.map(i => i.best_score);
                    const minScore = Math.min(...scores.filter(s => s !== null && s !== undefined && s !== -Infinity));
                    const maxScore = Math.max(...scores.filter(s => s !== null && s !== undefined));
                    const range = maxScore - minScore || 1;
                    
                    scores.forEach((score, i) => {
                        const height = score !== null && score !== undefined && score !== -Infinity
                            ? Math.max(5, ((score - minScore) / range) * 100)
                            : 5;
                        html += `<div class="chart-bar" style="height: ${height}%;" title="Iteration ${i + 1}: ${score !== null && score !== undefined ? score.toFixed(4) : 'N/A'}"></div>`;
                    });
                    
                    html += `
                            </div>
                        </div>
                    `;
                }
                
                if (exp.best_candidate && exp.best_candidate.code) {
                    html += `
                        <div>
                            <h4 style="margin-bottom: 12px;">Best Candidate Code</h4>
                            <div style="margin-bottom: 12px; font-size: 0.9rem;">
                                Generation: <strong>${exp.best_candidate.generation}</strong> | 
                                Mutation: <strong>${exp.best_candidate.mutation_type}</strong>
                                ${exp.best_candidate.score !== null ? ` | Score: <strong>${exp.best_candidate.score.toFixed(4)}</strong>` : ''}
                            </div>
                            <div class="code-block">${escapeHtml(exp.best_candidate.code)}</div>
                        </div>
                    `;
                }
                
                body.innerHTML = html;
                modal.classList.add('active');
                
            } catch (error) {
                console.error('Failed to load experiment details:', error);
                alert('Failed to load experiment details');
            }
        }
        
        function closeModal() {
            document.getElementById('detailModal').classList.remove('active');
        }
        
        async function stopExperiment(expId) {
            if (!confirm('Are you sure you want to stop this experiment?')) {
                return;
            }
            
            try {
                await fetch(`/api/experiments/${expId}/stop`, { method: 'POST' });
                refreshExperiments();
            } catch (error) {
                console.error('Failed to stop experiment:', error);
            }
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
        
        document.getElementById('createForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const btn = e.target.querySelector('button[type="submit"]');
            const originalText = btn.innerHTML;
            btn.innerHTML = '⏳ Creating...';
            btn.disabled = true;
            
            try {
                const customCode = document.getElementById('benchmarkCode').value.trim();
                
                const data = {
                    task_type: document.getElementById('taskType').value,
                    task_name: document.getElementById('taskName').value,
                    benchmark_type: customCode ? null : document.getElementById('benchmarkType').value,
                    benchmark_code: customCode || null,
                    search_algorithm: document.getElementById('searchAlgorithm').value,
                    max_iterations: parseInt(document.getElementById('maxIterations').value),
                    max_candidates_per_iteration: parseInt(document.getElementById('candidatesPerIteration').value),
                    maximize: document.getElementById('maximize').value === 'true',
                    target_metric: 'score',
                    priority: document.getElementById('priority').value
                };
                
                const response = await fetch('/api/experiments', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                if (result.id) {
                    alert(`Experiment created: ${result.id}`);
                    document.getElementById('taskName').value = '';
                    document.getElementById('benchmarkCode').value = '';
                    refreshExperiments();
                } else {
                    alert('Error: ' + (result.detail || 'Unknown error'));
                }
                
            } catch (error) {
                console.error('Failed to create experiment:', error);
                alert('Failed to create experiment: ' + error.message);
            } finally {
                btn.innerHTML = originalText;
                btn.disabled = false;
            }
        });
        
        document.getElementById('detailModal').addEventListener('click', (e) => {
            if (e.target.id === 'detailModal') {
                closeModal();
            }
        });
        
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                closeModal();
            }
        });
        
        refreshExperiments();
        
        setInterval(() => {
            const hasRunning = experimentsData.some(e => e.status === 'running' || e.status === 'pending');
            if (hasRunning) {
                refreshExperiments();
            }
        }, 3000);
    </script>
</body>
</html>
'''


@app.get("/api/status")
async def get_status():
    manager = get_manager()
    
    experiments = manager.list_experiments()
    running = [e for e in experiments if e["status"] == "running"]
    pending = [e for e in experiments if e["status"] == "pending"]
    
    return {
        "status": "online",
        "openai_configured": settings.has_openai_api_key,
        "model": settings.OPENAI_MODEL,
        "sandbox_timeout": settings.SANDBOX_TIMEOUT,
        "total_experiments": len(experiments),
        "running_experiments": len(running),
        "pending_experiments": len(pending)
    }


@app.get("/api/experiments")
async def list_experiments():
    manager = get_manager()
    return manager.list_experiments()


@app.post("/api/experiments")
async def create_experiment(request: CreateExperimentRequest):
    manager = get_manager()
    
    try:
        exp_id = manager.create_experiment(
            task_type=request.task_type,
            task_name=request.task_name,
            benchmark_code=request.benchmark_code,
            benchmark_type=request.benchmark_type,
            search_algorithm=request.search_algorithm,
            max_iterations=request.max_iterations,
            max_candidates_per_iteration=request.max_candidates_per_iteration,
            maximize=request.maximize,
            target_metric=request.target_metric,
            priority=request.priority
        )
        
        experiment = manager.get_experiment(exp_id)
        if experiment:
            success = manager.submit_experiment(experiment)
            if not success:
                logger.error(f"Failed to queue experiment {exp_id}")
        
        logger.info(f"Experiment {exp_id} created and queued")
        return {"id": exp_id, "status": "created_and_queued"}
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to create experiment: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/experiments/{exp_id}")
async def get_experiment(exp_id: str):
    manager = get_manager()
    experiment = manager.get_experiment(exp_id)
    
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    best_candidate = manager.get_best_candidate(exp_id)
    iterations = manager.get_iteration_history(exp_id)
    progress = manager.get_progress(exp_id)
    
    best_score = None
    if experiment.search_result and experiment.search_result.best_candidate:
        if experiment.search_result.best_candidate.evaluation:
            best_score = experiment.search_result.best_candidate.evaluation.score
    
    return {
        "id": experiment.id,
        "task_name": experiment.task_config.task_name,
        "task_type": experiment.task_config.task_type.value,
        "status": experiment.status.value,
        "priority": experiment.priority.name,
        "created_at": experiment.created_at.isoformat(),
        "started_at": experiment.started_at.isoformat() if experiment.started_at else None,
        "completed_at": experiment.completed_at.isoformat() if experiment.completed_at else None,
        "iteration_count": len(experiment.iterations),
        "current_iteration": experiment.progress.current_iteration,
        "total_iterations": experiment.progress.total_iterations,
        "current_phase": experiment.progress.current_phase,
        "best_score": best_score,
        "error": experiment.error,
        "error_traceback": experiment.error_traceback,
        "iterations": iterations,
        "progress": progress,
        "best_candidate": {
            "code": best_candidate.code if best_candidate else None,
            "generation": best_candidate.generation if best_candidate else None,
            "mutation_type": best_candidate.mutation_type if best_candidate else None,
            "score": best_candidate.evaluation.score if best_candidate and best_candidate.evaluation else None,
            "metrics": best_candidate.evaluation.metrics if best_candidate and best_candidate.evaluation else {},
            "created_at": best_candidate.created_at.isoformat() if best_candidate else None
        } if best_candidate else None
    }


@app.get("/api/experiments/{exp_id}/progress")
async def get_experiment_progress(exp_id: str):
    manager = get_manager()
    progress = manager.get_progress(exp_id)
    
    if not progress:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    return progress


@app.get("/api/experiments/{exp_id}/iterations")
async def get_iterations(exp_id: str):
    manager = get_manager()
    return manager.get_iteration_history(exp_id)


@app.get("/api/experiments/{exp_id}/best")
async def get_best_candidate(exp_id: str):
    manager = get_manager()
    best_candidate = manager.get_best_candidate(exp_id)
    
    if not best_candidate:
        raise HTTPException(status_code=404, detail="No best candidate found")
    
    return {
        "code": best_candidate.code,
        "generation": best_candidate.generation,
        "mutation_type": best_candidate.mutation_type,
        "score": best_candidate.evaluation.score if best_candidate.evaluation else None,
        "metrics": best_candidate.evaluation.metrics if best_candidate.evaluation else {},
        "created_at": best_candidate.created_at.isoformat()
    }


@app.post("/api/experiments/{exp_id}/stop")
async def stop_experiment(exp_id: str):
    manager = get_manager()
    experiment = manager.get_experiment(exp_id)
    
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    success = manager.stop_experiment(exp_id)
    
    if success:
        return {"status": "stop_requested", "id": exp_id}
    else:
        raise HTTPException(
            status_code=400, 
            detail=f"Experiment is not in a stoppable state: {experiment.status.value}"
        )


@app.delete("/api/experiments/{exp_id}")
async def delete_experiment(exp_id: str):
    manager = get_manager()
    experiment = manager.get_experiment(exp_id)
    
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    if experiment.status in [SearchStatus.RUNNING, SearchStatus.PENDING]:
        raise HTTPException(
            status_code=400,
            detail="Cannot delete running/pending experiment. Stop it first."
        )
    
    with manager._lock:
        del manager.experiments[exp_id]
    
    return {"status": "deleted", "id": exp_id}


@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }
