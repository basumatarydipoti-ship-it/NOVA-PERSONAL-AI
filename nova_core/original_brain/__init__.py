"""NOVA's isolated original-brain research package.

This package must not be imported by the production application until its
components have been implemented, tested, and deliberately integrated.
"""

from .assistant import AssistantResponse, CognitiveAssistant, format_cognitive_prompt
from .agent import AgentObservation, AgentPlan, AgentRun, AgentStep, AgentTool, AgentToolRegistry, GoalDirectedAgent
from .brain import BrainHealth, IntegratedBrain
from .candidate_runtime import CandidateChatResult, PersistentCandidateRuntime
from .conversation_store import ConversationStore
from .benchmark import load_benchmark, run_benchmark
from .config import BrainConfig
from .controlled_experiment import run_controlled_experiment
from .candidate_validation import BenchmarkResult, CandidateValidation, DEFAULT_BENCHMARKS, validate_candidate_across_benchmarks
from .capability_validation import CapabilityCheck, CapabilityValidationReport, run_capability_suite
from .curriculum_advisor import CurriculumRecommendation, recommend_curriculum_focus
from .curriculum_plan import CurriculumStageProposal, CurriculumTrainingPlan, build_curriculum_training_plan
from .performance import PerformanceEvaluator, PerformanceObservation, PerformanceReport
from .context import AssembledContext, ContextMessage, assemble_context
from .experiment_tracker import ExperimentTracker
from .experience import Experience, ExperienceKind
from .identity import founder_record, preferred_form_of_address
from .improvement_controller import ImprovementRecommendation, recommend_next_improvement
from .intent import Intent, IntentResult, classify_intent
from .knowledge import KnowledgeFact, KnowledgeMatch, KnowledgePath, KnowledgeStore
from .learning import LearningItem, LearningQueue
from .learning_policy import LearningDecision, assess_training_candidate
from .memory import Memory, MemoryLink, MemoryMatch, MemoryStore
from .semantic_memory import SemanticMemoryEncoder, SemanticPair, SemanticTriplet, SemanticTrainingConfig
from .semantic_multiview import MultiViewConfig, MultiViewSemanticEncoder, extract_multiview_features, multiview_vector
from .semantic_interaction import PairInteractionConfig, PairInteractionModel, pair_interaction_features
from .semantic_quality import RetrievalCandidate, RetrievalPolicy, RankedCandidate, RetrievalDecision, rank_retrieval_candidates, calibration_report, bootstrap_mean_interval
from .semantic_features import normalize_text, extract_features, hashed_feature_vector, feature_report, fit_feature_idf, explain_feature_overlap, feature_collision_report
from .semantic_mining import HardNegativeCandidate, mine_hard_negatives, to_unapproved_pairs
from .semantic_benchmark import SemanticBenchmarkCase, semantic_benchmark_digest, evaluate_semantic_benchmark
from .semantic_triplet_dataset import SemanticTripletDataset, semantic_triplet_digest, validate_semantic_triplet_dataset, build_semantic_triplet_dataset, write_semantic_triplets, load_semantic_triplets
from .semantic_triplet_training import SemanticTripletTrainingReport, train_semantic_triplet_candidate
from .semantic_dataset import SemanticDataset, build_semantic_dataset, validate_semantic_dataset, semantic_dataset_digest, load_semantic_pairs, write_semantic_pairs
from .semantic_training import SemanticTrainingReport, train_semantic_candidate
from .semantic_index import SemanticIndexEntry, SemanticMemoryIndex
from .model_registry import ModelRegistry
from .pipeline import run_training_pipeline
from .planner import CognitivePlan, create_plan
from .reasoning import ReasoningAssessment, ReasoningEngine, ReasoningEvidence, RankedEvidence
from .reflection import ReflectionResult, SelfReflection
from .runtime import CognitiveResult, CognitiveRuntime
from .release_readiness import REQUIRED_EVIDENCE, ReleaseEvidence, ReleaseReadinessReport, evaluate_release_readiness
from .preflight import run_training_preflight
from .model_v2 import NovaLanguageModelV2, NovaV2Config
from .pretraining_v2 import PackedPretrainingDataset, PretrainingConfig, train_v2_pretraining
from .supervised_v2 import SupervisedTurnDataset, SupervisedTrainingConfig, train_v2_supervised
from .dataset_engineering import prepare_training_dataset, build_dataset_manifest, verify_dataset_manifest, write_dataset_manifest
from .checkpoint_lineage import build_checkpoint_manifest, write_checkpoint_manifest, validate_checkpoint_manifest, verify_checkpoint_manifest
from .cached_inference_v2 import V2KVCache, cached_forward, V2CachedGenerator

__all__ = [
    "NovaLanguageModelV2",
    "NovaV2Config",
    "PackedPretrainingDataset",
    "PretrainingConfig",
    "train_v2_pretraining",
    "SupervisedTurnDataset",
    "SupervisedTrainingConfig",
    "train_v2_supervised",
    "prepare_training_dataset",
    "build_dataset_manifest",
    "verify_dataset_manifest",
    "write_dataset_manifest",
    "build_checkpoint_manifest",
    "write_checkpoint_manifest",
    "validate_checkpoint_manifest",
    "verify_checkpoint_manifest",
    "V2KVCache",
    "cached_forward",
    "V2CachedGenerator",
    "run_training_preflight",
    "REQUIRED_EVIDENCE",
    "ReleaseEvidence",
    "ReleaseReadinessReport",
    "evaluate_release_readiness",
    "AgentObservation",
    "AgentPlan",
    "AgentRun",
    "AgentStep",
    "AgentTool",
    "AgentToolRegistry",
    "GoalDirectedAgent",
    "BrainConfig",
    "BrainHealth",
    "IntegratedBrain",
    "CandidateChatResult",
    "PersistentCandidateRuntime",
    "ConversationStore",
    "run_controlled_experiment",
    "BenchmarkResult",
    "CandidateValidation",
    "DEFAULT_BENCHMARKS",
    "validate_candidate_across_benchmarks",
    "CapabilityCheck",
    "CapabilityValidationReport",
    "run_capability_suite",
    "CurriculumRecommendation",
    "recommend_curriculum_focus",
    "CurriculumStageProposal",
    "CurriculumTrainingPlan",
    "build_curriculum_training_plan",
    "PerformanceEvaluator",
    "PerformanceObservation",
    "PerformanceReport",
    "AssistantResponse",
    "CognitiveAssistant",
    "format_cognitive_prompt",
    "load_benchmark",
    "run_benchmark",
    "Memory",
    "MemoryLink",
    "MemoryMatch",
    "MemoryStore",
    "normalize_text",
    "extract_features",
    "hashed_feature_vector",
    "feature_report",
    "fit_feature_idf",
    "explain_feature_overlap",
    "feature_collision_report",
    "HardNegativeCandidate",
    "mine_hard_negatives",
    "to_unapproved_pairs",
    "SemanticBenchmarkCase",
    "semantic_benchmark_digest",
    "evaluate_semantic_benchmark",
    "SemanticMemoryEncoder",
    "MultiViewConfig",
    "MultiViewSemanticEncoder",
    "extract_multiview_features",
    "multiview_vector",
    "PairInteractionConfig",
    "PairInteractionModel",
    "pair_interaction_features",
    "RetrievalCandidate",
    "RetrievalPolicy",
    "RankedCandidate",
    "RetrievalDecision",
    "rank_retrieval_candidates",
    "calibration_report",
    "bootstrap_mean_interval",
    "SemanticPair",
    "SemanticTriplet",
    "SemanticTripletDataset",
    "semantic_triplet_digest",
    "validate_semantic_triplet_dataset",
    "build_semantic_triplet_dataset",
    "write_semantic_triplets",
    "load_semantic_triplets",
    "SemanticTripletTrainingReport",
    "train_semantic_triplet_candidate",
    "SemanticTrainingConfig",
    "SemanticDataset",
    "build_semantic_dataset",
    "validate_semantic_dataset",
    "semantic_dataset_digest",
    "load_semantic_pairs",
    "write_semantic_pairs",
    "SemanticTrainingReport",
    "train_semantic_candidate",
    "SemanticIndexEntry",
    "SemanticMemoryIndex",
    "KnowledgeFact",
    "KnowledgeMatch",
    "KnowledgePath",
    "KnowledgeStore",
    "AssembledContext",
    "ContextMessage",
    "assemble_context",
    "ImprovementRecommendation",
    "recommend_next_improvement",
    "Intent",
    "IntentResult",
    "classify_intent",
    "CognitivePlan",
    "create_plan",
    "CognitiveResult",
    "CognitiveRuntime",
    "ReasoningAssessment",
    "ReasoningEngine",
    "ReasoningEvidence",
    "RankedEvidence",
    "ReflectionResult",
    "SelfReflection",
    "ExperimentTracker",
    "Experience",
    "ExperienceKind",
    "LearningDecision",
    "assess_training_candidate",
    "LearningItem",
    "LearningQueue",
    "ModelRegistry",
    "run_training_pipeline",
    "founder_record",
    "preferred_form_of_address",
]
