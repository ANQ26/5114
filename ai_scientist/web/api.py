import asyncio
import threading
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from loguru import logger

from ai_scientist.config import settings
from ai_scientist.core.models import SearchStatus, TaskType
from ai_scientist.scheduler import (
    AIScientistScheduler, 
    get_scheduler,
    SearchAlgorithm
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


class IterationHistoryItem(BaseModel):
    iteration: int
    candidates_generated: int
    candidates_evaluated: int
    best_score: float
    average_score: float
    improvements: int
    timestamp: str


class BestCandidateResponse(BaseModel):
    code: str
    generation: int
    mutation_type: str
    score: Optional[float] = None
    metrics: Dict[str, Any] = {}
    created_at: str


running_experiments: Dict[str, threading.Thread] = {}


def run_experiment_background(exp_id: str):
    scheduler = get_scheduler()
    try:
        scheduler.run_experiment(exp_id)
    except Exception as e:
        logger.error(f"Background experiment error: {e}")
    finally:
        if exp_id in running_experiments:
            del running_experiments[exp_id]


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("AI Scientist Web API starting up...")
    
    if not settings.has_openai_api_key:
        logger.warning("OPENAI_API_KEY not configured. Please set it in .env file.")
    
    yield
    
    logger.info("AI Scientist Web API shutting down...")


app = FastAPI(
    title="AI Scientist API",
    description="AI-driven algorithm discovery and optimization system",
    version="0.1.0",
    lifespan=lifespan
)

try:
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    templates_dir = os.path.join(os.path.dirname(__file__), "templates")
    
    if os.path.exists(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")
    
    if os.path.exists(templates_dir):
        templates = Jinja2Templates(directory=templates_dir)
    else:
        templates = None
except:
    templates = None

import os


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    if templates:
        return templates.TemplateResponse("index.html", {"request": request})
    return HTMLResponse(content="""
<!DOCTYPE html>
<html>
<head>
    <title>AI Scientist</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; }
        h1 { color: #2c3e50; }
        .card { border: 1px solid #ddd; border-radius: 8px; padding: 20px; margin: 20px 0; }
        .status-running { color: #3498db; }
        .status-completed { color: #27ae60; }
        .status-failed { color: #e74c3c; }
        .status-pending { color: #f39c12; }
        button { background: #3498db; color: white; border: none; padding: 10px 20px; border-radius: 4px; cursor: pointer; }
        button:hover { background: #2980b9; }
        input, select { padding: 8px; margin: 5px 0; width: 100%; box-sizing: border-box; }
        .form-group { margin: 10px 0; }
        label { display: block; margin-bottom: 5px; font-weight: bold; }
        pre { background: #f8f8f8; padding: 15px; border-radius: 4px; overflow-x: auto; }
    </style>
</head>
<body>
    <h1>🤖 AI Scientist</h1>
    <p>AI-driven algorithm discovery and optimization system using LLM + Tree Search</p>
    
    <div class="card">
        <h2>Create New Experiment</h2>
        <form id="createForm">
            <div class="form-group">
                <label>Task Name</label>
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
                <label>Benchmark Type</label>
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
            <div class="form-group">
                <label>Max Iterations</label>
                <input type="number" id="maxIterations" value="50" min="1" max="1000">
            </div>
            <div class="form-group">
                <label>Candidates per Iteration</label>
                <input type="number" id="candidatesPerIteration" value="3" min="1" max="20">
            </div>
            <button type="submit">🚀 Create & Run Experiment</button>
        </form>
    </div>
    
    <div class="card">
        <h2>Experiments</h2>
        <button onclick="refreshExperiments()">🔄 Refresh</button>
        <div id="experimentsList">
            <p>No experiments yet. Create one above!</p>
        </div>
    </div>
    
    <div class="card" id="experimentDetail" style="display:none;">
        <h2>Experiment Detail</h2>
        <div id="detailContent"></div>
    </div>

    <script>
        async function refreshExperiments() {
            const response = await fetch('/api/experiments');
            const data = await response.json();
            const list = document.getElementById('experimentsList');
            
            if (data.length === 0) {
                list.innerHTML = '<p>No experiments yet. Create one above!</p>';
                return;
            }
            
            let html = '<table style="width:100%;border-collapse:collapse;">';
            html += '<tr style="background:#f0f0f0;"><th>ID</th><th>Name</th><th>Type</th><th>Status</th><th>Best Score</th><th>Actions</th></tr>';
            
            data.forEach(exp => {
                const statusClass = 'status-' + exp.status;
                html += `<tr style="border-bottom:1px solid #ddd;">
                    <td><code>${exp.id}</code></td>
                    <td>${exp.task_name}</td>
                    <td>${exp.task_type}</td>
                    <td class="${statusClass}">${exp.status}</td>
                    <td>${exp.best_score !== null ? exp.best_score.toFixed(4) : '-'}</td>
                    <td><button onclick="viewExperiment('${exp.id}')">View</button></td>
                </tr>`;
            });
            
            html += '</table>';
            list.innerHTML = html;
        }
        
        async function viewExperiment(expId) {
            const response = await fetch(`/api/experiments/${expId}`);
            const exp = await response.json();
            
            const detailDiv = document.getElementById('experimentDetail');
            const content = document.getElementById('detailContent');
            
            let html = `<p><strong>ID:</strong> <code>${exp.id}</code></p>`;
            html += `<p><strong>Name:</strong> ${exp.task_name}</p>`;
            html += `<p><strong>Type:</strong> ${exp.task_type}</p>`;
            html += `<p><strong>Status:</strong> <span class="status-${exp.status}">${exp.status}</span></p>`;
            html += `<p><strong>Created:</strong> ${exp.created_at}</p>`;
            if (exp.started_at) html += `<p><strong>Started:</strong> ${exp.started_at}</p>`;
            if (exp.completed_at) html += `<p><strong>Completed:</strong> ${exp.completed_at}</p>`;
            html += `<p><strong>Iterations:</strong> ${exp.iteration_count}</p>`;
            if (exp.best_score !== null) html += `<p><strong>Best Score:</strong> ${exp.best_score.toFixed(4)}</p>`;
            
            if (exp.error) {
                html += `<p style="color:#e74c3c;"><strong>Error:</strong> ${exp.error}</p>`;
            }
            
            html += '<h3>Iteration History</h3>';
            html += '<div id="iterationChart" style="height:200px;background:#f8f8f8;border-radius:4px;padding:10px;">';
            if (exp.iterations && exp.iterations.length > 0) {
                html += '<p>Best Score over Iterations:</p>';
                html += '<svg width="100%" height="150">';
                const scores = exp.iterations.map(i => i.best_score);
                const minScore = Math.min(...scores);
                const maxScore = Math.max(...scores);
                const range = maxScore - minScore || 1;
                const width = 100 / scores.length;
                
                scores.forEach((score, i) => {
                    const height = ((score - minScore) / range) * 100;
                    const x = i * width;
                    html += `<rect x="${x}%" y="${100-height}%" width="${width-1}%" height="${height}%" 
                             fill="#3498db" opacity="0.7" rx="2"/>`;
                });
                html += '</svg>';
            }
            html += '</div>';
            
            if (exp.best_candidate) {
                html += '<h3>Best Candidate Code</h3>';
                html += `<pre>${escapeHtml(exp.best_candidate.code)}</pre>`;
                html += `<p><strong>Generation:</strong> ${exp.best_candidate.generation}</p>`;
                html += `<p><strong>Mutation Type:</strong> ${exp.best_candidate.mutation_type}</p>`;
                if (exp.best_candidate.score !== null) {
                    html += `<p><strong>Score:</strong> ${exp.best_candidate.score.toFixed(4)}</p>`;
                }
            }
            
            content.innerHTML = html;
            detailDiv.style.display = 'block';
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
        
        document.getElementById('createForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const data = {
                task_type: document.getElementById('taskType').value,
                task_name: document.getElementById('taskName').value,
                benchmark_type: document.getElementById('benchmarkType').value,
                search_algorithm: document.getElementById('searchAlgorithm').value,
                max_iterations: parseInt(document.getElementById('maxIterations').value),
                max_candidates_per_iteration: parseInt(document.getElementById('candidatesPerIteration').value),
                maximize: true,
                target_metric: 'score'
            };
            
            const response = await fetch('/api/experiments', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });
            
            const result = await response.json();
            alert('Experiment created: ' + result.id);
            refreshExperiments();
        });
        
        refreshExperiments();
        
        setInterval(async () => {
            const list = document.getElementById('experimentsList');
            if (list.innerHTML.includes('running')) {
                refreshExperiments();
            }
        }, 5000);
    </script>
</body>
</html>
    """)


@app.get("/api/status")
async def get_status():
    return {
        "status": "online",
        "openai_configured": settings.has_openai_api_key,
        "model": settings.OPENAI_MODEL,
        "running_experiments": list(running_experiments.keys())
    }


@app.get("/api/experiments")
async def list_experiments():
    scheduler = get_scheduler()
    return scheduler.list_experiments()


@app.post("/api/experiments")
async def create_experiment(
    request: CreateExperimentRequest,
    background_tasks: BackgroundTasks
):
    scheduler = get_scheduler()
    
    try:
        exp_id = scheduler.create_experiment(
            task_type=request.task_type,
            task_name=request.task_name,
            benchmark_code=request.benchmark_code,
            benchmark_type=request.benchmark_type,
            search_algorithm=request.search_algorithm,
            max_iterations=request.max_iterations,
            max_candidates_per_iteration=request.max_candidates_per_iteration,
            maximize=request.maximize,
            target_metric=request.target_metric
        )
        
        thread = threading.Thread(
            target=run_experiment_background,
            args=(exp_id,),
            daemon=True
        )
        thread.start()
        running_experiments[exp_id] = thread
        
        return {"id": exp_id, "status": "created_and_started"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/experiments/{exp_id}")
async def get_experiment(exp_id: str):
    scheduler = get_scheduler()
    experiment = scheduler.get_experiment(exp_id)
    
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    best_candidate = scheduler.get_best_candidate(exp_id)
    iterations = scheduler.get_iteration_history(exp_id)
    
    return {
        "id": experiment.id,
        "task_name": experiment.task_config.task_name,
        "task_type": experiment.task_config.task_type.value,
        "status": experiment.status.value,
        "created_at": experiment.created_at.isoformat(),
        "started_at": experiment.started_at.isoformat() if experiment.started_at else None,
        "completed_at": experiment.completed_at.isoformat() if experiment.completed_at else None,
        "iteration_count": len(experiment.iterations),
        "best_score": (
            experiment.search_result.best_candidate.evaluation.score
            if experiment.search_result and experiment.search_result.best_candidate and experiment.search_result.best_candidate.evaluation
            else None
        ),
        "error": experiment.error,
        "iterations": iterations,
        "best_candidate": {
            "code": best_candidate.code if best_candidate else None,
            "generation": best_candidate.generation if best_candidate else None,
            "mutation_type": best_candidate.mutation_type if best_candidate else None,
            "score": best_candidate.evaluation.score if best_candidate and best_candidate.evaluation else None,
            "metrics": best_candidate.evaluation.metrics if best_candidate and best_candidate.evaluation else {},
            "created_at": best_candidate.created_at.isoformat() if best_candidate else None
        } if best_candidate else None
    }


@app.get("/api/experiments/{exp_id}/iterations")
async def get_iterations(exp_id: str):
    scheduler = get_scheduler()
    return scheduler.get_iteration_history(exp_id)


@app.get("/api/experiments/{exp_id}/best")
async def get_best_candidate(exp_id: str):
    scheduler = get_scheduler()
    best_candidate = scheduler.get_best_candidate(exp_id)
    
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
    scheduler = get_scheduler()
    experiment = scheduler.get_experiment(exp_id)
    
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    scheduler.stop_experiment(exp_id)
    return {"status": "stopped", "id": exp_id}
