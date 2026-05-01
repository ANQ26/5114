import argparse
import sys
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))

from ai_scientist.config import settings


def run_web_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    import uvicorn
    logger.info(f"Starting AI Scientist Web Server on {host}:{port}")
    
    if not settings.has_openai_api_key:
        logger.warning("=" * 60)
        logger.warning("WARNING: OPENAI_API_KEY not configured!")
        logger.warning("Please copy .env.example to .env and set your API key.")
        logger.warning("=" * 60)
    
    uvicorn.run(
        "ai_scientist.web.api:app",
        host=host,
        port=port,
        reload=reload
    )


def run_cli_experiment(args):
    from ai_scientist.scheduler import get_scheduler
    
    scheduler = get_scheduler()
    
    exp_id = scheduler.create_experiment(
        task_type=args.task_type,
        task_name=args.task_name or f"{args.task_type}_experiment",
        benchmark_type=args.benchmark_type,
        search_algorithm=args.search_algorithm,
        max_iterations=args.max_iterations,
        max_candidates_per_iteration=args.candidates_per_iteration,
        maximize=True,
        target_metric="score"
    )
    
    logger.info(f"Created experiment: {exp_id}")
    
    experiment = scheduler.run_experiment(exp_id)
    
    logger.info("=" * 60)
    logger.info(f"Experiment {exp_id} completed!")
    logger.info(f"Status: {experiment.status.value}")
    
    if experiment.search_result and experiment.search_result.best_candidate:
        best = experiment.search_result.best_candidate
        logger.info(f"Best score: {best.evaluation.score if best.evaluation else 'N/A'}")
        logger.info(f"Best generation: {best.generation}")
        logger.info(f"Mutation type: {best.mutation_type}")
        
        if best.evaluation:
            logger.info(f"Metrics: {best.evaluation.metrics}")
        
        logger.info("=" * 60)
        logger.info("Best candidate code:")
        logger.info(best.code)
        logger.info("=" * 60)
    else:
        logger.warning("No best candidate found")
        if experiment.error:
            logger.error(f"Error: {experiment.error}")


def main():
    parser = argparse.ArgumentParser(
        description="AI Scientist - AI-driven algorithm discovery and optimization system"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    web_parser = subparsers.add_parser("web", help="Start web server")
    web_parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    web_parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    web_parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    
    run_parser = subparsers.add_parser("run", help="Run experiment from CLI")
    run_parser.add_argument("--task-type", required=True, 
                           choices=["time_series", "combinatorial_optimization"],
                           help="Type of task")
    run_parser.add_argument("--task-name", help="Name of the experiment")
    run_parser.add_argument("--benchmark-type", 
                           choices=["moving_average", "exponential_smoothing", "holt", "tsp", "knapsack"],
                           help="Benchmark algorithm type")
    run_parser.add_argument("--search-algorithm", default="mcts",
                           choices=["mcts", "beam_search"],
                           help="Search algorithm to use")
    run_parser.add_argument("--max-iterations", type=int, default=50,
                           help="Maximum number of iterations")
    run_parser.add_argument("--candidates-per-iteration", type=int, default=3,
                           help="Number of candidates per iteration")
    
    args = parser.parse_args()
    
    if args.command == "web":
        run_web_server(host=args.host, port=args.port, reload=args.reload)
    elif args.command == "run":
        run_cli_experiment(args)
    else:
        parser.print_help()
        print("\nExample usage:")
        print("  python main.py web                # Start web server")
        print("  python main.py web --port 8080   # Start on port 8080")
        print("  python main.py run --task-type time_series --benchmark-type moving_average")


if __name__ == "__main__":
    main()
