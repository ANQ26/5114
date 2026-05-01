import argparse
import sys
import time
import signal
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))

from ai_scientist.config import settings


def setup_logging():
    if settings.LOG_TO_FILE:
        logger.add(
            settings.LOG_FILE_PATH,
            level=settings.LOG_LEVEL,
            rotation="10 MB",
            compression="zip"
        )
    logger.info(f"Logging initialized. Level: {settings.LOG_LEVEL}")


def run_web_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    import uvicorn
    logger.info("=" * 60)
    logger.info("AI Scientist Web Server")
    logger.info("=" * 60)
    logger.info(f"Host: {host}")
    logger.info(f"Port: {port}")
    logger.info(f"Max concurrent experiments: {settings.MAX_CONCURRENT_EXPERIMENTS}")
    logger.info(f"Default search algorithm: {settings.DEFAULT_SEARCH_ALGORITHM}")
    logger.info("=" * 60)
    
    if not settings.has_openai_api_key:
        logger.warning("=" * 60)
        logger.warning("WARNING: OPENAI_API_KEY not configured!")
        logger.warning("Please copy .env.example to .env and set your API key.")
        logger.warning("=" * 60)
    else:
        logger.info(f"OpenAI Model: {settings.OPENAI_MODEL}")
    
    uvicorn.run(
        "ai_scientist.web.api:app",
        host=host,
        port=port,
        reload=reload
    )


def run_cli_experiment(args):
    from ai_scientist.core.models import SearchStatus
    from ai_scientist.scheduler import get_manager, shutdown_manager, ExperimentPriority
    
    setup_logging()
    
    logger.info("=" * 60)
    logger.info("AI Scientist - CLI Experiment")
    logger.info("=" * 60)
    
    try:
        priority = ExperimentPriority[args.priority.upper()]
    except KeyError:
        priority = ExperimentPriority.NORMAL
    
    manager = get_manager(max_concurrent=settings.MAX_CONCURRENT_EXPERIMENTS)
    
    exp_id = manager.create_experiment(
        task_type=args.task_type,
        task_name=args.task_name or f"{args.task_type}_experiment",
        benchmark_type=args.benchmark_type,
        search_algorithm=args.search_algorithm,
        max_iterations=args.max_iterations,
        max_candidates_per_iteration=args.candidates_per_iteration,
        maximize=args.maximize,
        target_metric="score",
        priority=args.priority
    )
    
    logger.info(f"Created experiment: {exp_id}")
    logger.info(f"Task type: {args.task_type}")
    logger.info(f"Search algorithm: {args.search_algorithm}")
    logger.info(f"Max iterations: {args.max_iterations}")
    logger.info(f"Priority: {priority.name}")
    logger.info("=" * 60)
    
    experiment = manager.get_experiment(exp_id)
    if experiment:
        manager.submit_experiment(experiment)
    
    logger.info("Waiting for experiment to complete...")
    
    def signal_handler(signum, frame):
        logger.info(f"\nReceived signal {signum}, stopping experiment...")
        manager.stop_experiment(exp_id)
        shutdown_manager()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    while True:
        experiment = manager.get_experiment(exp_id)
        if not experiment:
            logger.error("Experiment not found")
            break
        
        progress = manager.get_progress(exp_id)
        if progress:
            logger.info(
                f"[Status: {experiment.status.value}] "
                f"Iteration: {progress['current_iteration']}/{progress['total_iterations']} "
                f"({progress['progress_percent']:.1f}%) "
                f"Phase: {progress['current_phase']}"
            )
        
        if experiment.status in [SearchStatus.COMPLETED, SearchStatus.FAILED]:
            break
        
        time.sleep(2)
    
    logger.info("=" * 60)
    logger.info(f"Experiment {exp_id} completed!")
    logger.info(f"Status: {experiment.status.value}")
    
    if experiment.error:
        logger.error(f"Error: {experiment.error}")
        if experiment.error_traceback and args.verbose:
            logger.error(f"Traceback:\n{experiment.error_traceback}")
    
    best_candidate = manager.get_best_candidate(exp_id)
    if best_candidate:
        logger.info(f"Best score: {best_candidate.evaluation.score if best_candidate.evaluation else 'N/A'}")
        logger.info(f"Best generation: {best_candidate.generation}")
        logger.info(f"Mutation type: {best_candidate.mutation_type}")
        
        if best_candidate.evaluation:
            logger.info(f"Metrics: {best_candidate.evaluation.metrics}")
        
        if args.show_code:
            logger.info("=" * 60)
            logger.info("Best candidate code:")
            logger.info("=" * 60)
            logger.info(best_candidate.code)
            logger.info("=" * 60)
    else:
        logger.warning("No best candidate found")
    
    shutdown_manager()
    logger.info("=" * 60)


def list_experiments_cmd(args):
    from ai_scientist.scheduler import get_manager, shutdown_manager
    
    manager = get_manager()
    experiments = manager.list_experiments()
    
    if not experiments:
        logger.info("No experiments found")
        return
    
    logger.info(f"Found {len(experiments)} experiments:\n")
    
    for exp in experiments:
        status_color = {
            'pending': 'yellow',
            'running': 'blue',
            'completed': 'green',
            'failed': 'red'
        }.get(exp['status'], 'white')
        
        best_score_str = f"{exp['best_score']:.4f}" if exp['best_score'] is not None else "N/A"
        
        logger.info(
            f"  [{exp['id']}] {exp['task_name']} "
            f"| Status: {exp['status']} "
            f"| Type: {exp['task_type']} "
            f"| Score: {best_score_str}"
        )
    
    shutdown_manager()


def main():
    parser = argparse.ArgumentParser(
        description="AI Scientist - AI-driven algorithm discovery and optimization system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py web                        # Start web server on port 8000
  python main.py web --port 8080           # Start web server on port 8080
  
  python main.py run --task-type time_series --benchmark-type moving_average
  python main.py run --task-type combinatorial_optimization --benchmark-type tsp
  
  python main.py list                       # List all experiments
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    web_parser = subparsers.add_parser("web", help="Start web server")
    web_parser.add_argument("--host", default="0.0.0.0", help="Host to bind to (default: 0.0.0.0)")
    web_parser.add_argument("--port", type=int, default=8000, help="Port to bind to (default: 8000)")
    web_parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    
    run_parser = subparsers.add_parser("run", help="Run experiment from CLI")
    run_parser.add_argument("--task-type", required=True, 
                           choices=["time_series", "combinatorial_optimization"],
                           help="Type of task")
    run_parser.add_argument("--task-name", help="Name of the experiment")
    run_parser.add_argument("--benchmark-type", 
                           choices=["moving_average", "exponential_smoothing", "holt", "tsp", "knapsack"],
                           default="moving_average",
                           help="Benchmark algorithm type")
    run_parser.add_argument("--search-algorithm", default="mcts",
                           choices=["mcts", "beam_search"],
                           help="Search algorithm to use (default: mcts)")
    run_parser.add_argument("--max-iterations", type=int, default=50,
                           help="Maximum number of iterations (default: 50)")
    run_parser.add_argument("--candidates-per-iteration", type=int, default=3,
                           help="Number of candidates per iteration (default: 3)")
    run_parser.add_argument("--priority", default="normal",
                           choices=["low", "normal", "high", "critical"],
                           help="Experiment priority (default: normal)")
    run_parser.add_argument("--maximize", action="store_true", default=True,
                           help="Maximize the score (default: True)")
    run_parser.add_argument("--minimize", action="store_false", dest="maximize",
                           help="Minimize the score")
    run_parser.add_argument("--show-code", action="store_true",
                           help="Show the best candidate code")
    run_parser.add_argument("--verbose", "-v", action="store_true",
                           help="Show verbose output including tracebacks")
    
    list_parser = subparsers.add_parser("list", help="List all experiments")
    
    args = parser.parse_args()
    
    if args.command == "web":
        run_web_server(host=args.host, port=args.port, reload=args.reload)
    elif args.command == "run":
        run_cli_experiment(args)
    elif args.command == "list":
        list_experiments_cmd(args)
    else:
        parser.print_help()
        print("\nExample usage:")
        print("  python main.py web                          # Start web server")
        print("  python main.py web --port 8080             # Start on port 8080")
        print("  python main.py run --task-type time_series  # Run time series experiment")


if __name__ == "__main__":
    main()
