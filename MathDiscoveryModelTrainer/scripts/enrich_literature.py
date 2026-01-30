"""
Literature enrichment pipeline for MathDiscoveryModelTrainer.
Harvests papers from arXiv, enriches with Semantic Scholar citations, 
and integrates OpenAlex emerging concepts into the knowledge base.
"""

import json
import time
import asyncio
import aiohttp
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import logging
from dataclasses import dataclass

from prefect import task, get_run_logger
import arxiv
import requests
from bs4 import BeautifulSoup

from utils.config_loader import load_config
from utils.pipeline_state import PipelineState


@dataclass
class PaperMetadata:
    """Metadata structure for research papers."""
    id: str
    title: str
    authors: List[str]
    abstract: str
    published: datetime
    categories: List[str]
    doi: Optional[str] = None
    citation_count: int = 0
    influential_citation_count: int = 0
    openalex_concepts: List[str] = None
    mathematical_relevance_score: float = 0.0
    domains: List[str] = None


class LiteratureEnrichmentPipeline:
    """Pipeline for harvesting and enriching mathematical literature."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.max_source_per_stage = config["curriculum_versions"]["v2"]["max_source_per_stage"]
        self.state_manager = PipelineState()
        
        # Domain-specific search queries
        self.domain_queries = {
            "optimal_transport": [
                "optimal transport machine learning",
                "wasserstein distance neural networks",
                "sinkhorn algorithm deep learning"
            ],
            "information_geometry": [
                "information geometry neural networks",
                "fisher information deep learning",
                "riemannian optimization machine learning"
            ],
            "tropical_algebra": [
                "tropical algebra deep learning",
                "tropical geometry neural networks",
                "min-plus algebra machine learning"
            ],
            "symplectic_geometry": [
                "symplectic geometry machine learning",
                "hamiltonian neural networks",
                "symplectic integrators deep learning"
            ],
            "topology": [
                "topological data analysis deep learning",
                "persistent homology machine learning",
                "algebraic topology neural networks"
            ],
            "category_theory": [
                "category theory machine learning",
                "functorial methods deep learning",
                "monoidal categories neural networks"
            ],
            "algebraic_topology": [
                "algebraic topology deep learning",
                "homological algebra machine learning",
                "cohomology neural networks"
            ],
            "geometric_deep_learning": [
                "geometric deep learning",
                "graph neural networks geometry",
                "manifold learning neural networks"
            ],
            "information_theory": [
                "information theory deep learning",
                "mutual information neural networks",
                "information bottleneck deep learning"
            ]
        }
        
        # Semantic Scholar API setup
        self.semantic_scholar_api = "https://api.semanticscholar.org/graph/v1/paper"
        self.openalex_api = "https://api.openalex.org/works"
        
        # Session for HTTP requests
        self.session = None
    
    async def __aenter__(self):
        """Async context manager entry."""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
            headers={"User-Agent": "MathDiscoveryModelTrainer/1.0"}
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()
    
    def calculate_mathematical_relevance(self, paper: arxiv.Result) -> float:
        """Calculate mathematical relevance score for a paper."""
        title = paper.title.lower()
        abstract = paper.summary.lower()
        categories = " ".join(paper.categories).lower()
        
        # Mathematical keywords and their weights
        mathematical_terms = {
            "mathematical": 0.8,
            "theorem": 0.7,
            "proof": 0.6,
            "lemma": 0.6,
            "corollary": 0.5,
            "axiom": 0.5,
            "hypothesis": 0.4,
            "conjecture": 0.7,
            "algorithm": 0.5,
            "optimization": 0.6,
            "convergence": 0.5,
            "stability": 0.5,
            "analysis": 0.4,
            "bounds": 0.5,
            "inequality": 0.6,
            "norm": 0.4,
            "metric": 0.5,
            "topology": 0.8,
            "geometry": 0.7,
            "algebra": 0.7,
            "category": 0.7,
            "symplectic": 0.8,
            "tropical": 0.8,
            "optimal transport": 0.9,
            "information geometry": 0.9,
            "sinkhorn": 0.8,
            "wasserstein": 0.8
        }
        
        relevance_score = 0.0
        
        # Check title, abstract, and categories for mathematical terms
        text_content = f"{title} {abstract} {categories}"
        
        for term, weight in mathematical_terms.items():
            if term in text_content:
                # Count occurrences and weight by position (title > abstract > categories)
                count = text_content.count(term)
                if term in title:
                    relevance_score += weight * count * 2.0  # Title gets double weight
                elif term in abstract:
                    relevance_score += weight * count * 1.5  # Abstract gets 1.5x weight
                else:
                    relevance_score += weight * count  # Categories get normal weight
        
        # Boost for math categories
        math_categories = ["math.", "cs.LG", "cs.AI", "cs.CV", "cs.NE"]
        for cat in paper.categories:
            if any(cat.startswith(math_cat) for math_cat in math_categories):
                relevance_score += 0.3
        
        # Normalize to [0, 1] range (rough normalization)
        relevance_score = min(relevance_score / 10.0, 1.0)
        
        return relevance_score
    
    def extract_domains(self, paper: arxiv.Result) -> List[str]:
        """Extract mathematical domains from paper."""
        domains = []
        title_abstract = f"{paper.title.lower()} {paper.summary.lower()}"
        categories = " ".join(paper.categories).lower()
        text_content = f"{title_abstract} {categories}"
        
        for domain, queries in self.domain_queries.items():
            domain_score = 0
            for query in queries:
                if query.lower() in text_content:
                    domain_score += 1
            
            if domain_score > 0:
                domains.append(domain)
        
        return domains
    
    async def search_arxiv_by_domain(
        self, 
        domain: str, 
        max_results: int = 20,
        days_back: int = 365
    ) -> List[PaperMetadata]:
        """Search arXiv for papers in a specific domain."""
        logger = get_run_logger()
        
        queries = self.domain_queries.get(domain, [])
        papers = []
        
        for query in queries:
            try:
                # Build arXiv query with time constraint
                date_constraint = f"submittedDate:[{datetime.now() - timedelta(days=days_back)}TO{datetime.now()}]"
                full_query = f"{query} AND ({date_constraint})"
                
                # Search arXiv
                search = arxiv.Search(
                    query=full_query,
                    max_results=max_results // len(queries),  # Distribute results across queries
                    sort_by=arxiv.SortCriterion.Relevance
                )
                
                arxiv_papers = list(search.results())
                
                for arxiv_paper in arxiv_papers:
                    # Calculate relevance and extract domains
                    relevance = self.calculate_mathematical_relevance(arxiv_paper)
                    domains = self.extract_domains(arxiv_paper)
                    
                    if relevance > 0.3:  # Filter low relevance papers
                        paper = PaperMetadata(
                            id=arxiv_paper.get_short_id(),
                            title=arxiv_paper.title,
                            authors=[author.name for author in arxiv_paper.authors],
                            abstract=arxiv_paper.summary,
                            published=arxiv_paper.published,
                            categories=arxiv_paper.categories,
                            mathematical_relevance_score=relevance,
                            domains=domains
                        )
                        papers.append(paper)
                
                logger.info(f"Found {len(arxiv_papers)} papers for domain '{domain}' with query '{query}'")
                
                # Rate limiting
                await asyncio.sleep(1)
                
            except Exception as e:
                logger.error(f"Error searching arXiv for domain '{domain}': {e}")
                continue
        
        # Remove duplicates and sort by relevance
        seen_ids = set()
        unique_papers = []
        
        for paper in papers:
            if paper.id not in seen_ids:
                seen_ids.add(paper.id)
                unique_papers.append(paper)
        
        unique_papers.sort(key=lambda x: x.mathematical_relevance_score, reverse=True)
        
        logger.info(f"Total unique papers for domain '{domain}': {len(unique_papers)}")
        return unique_papers[:max_results]
    
    async def enrich_with_semantic_scholar(self, papers: List[PaperMetadata]) -> List[PaperMetadata]:
        """Enrich papers with Semantic Scholar citation data."""
        logger = get_run_logger()
        
        enriched_papers = []
        
        for paper in papers:
            try:
                # Try to find paper by title
                search_url = f"https://api.semanticscholar.org/graph/v1/paper/search"
                params = {
                    "query": paper.title,
                    "fields": "paperId,citationCount,influentialCitationCount,doi",
                    "limit": 1
                }
                
                async with self.session.get(search_url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        if data.get("data"):
                            result = data["data"][0]
                            paper.citation_count = result.get("citationCount", 0)
                            paper.influential_citation_count = result.get("influentialCitationCount", 0)
                            paper.doi = result.get("paperId")
                
                enriched_papers.append(paper)
                
                # Rate limiting
                await asyncio.sleep(0.1)
                
            except Exception as e:
                logger.warning(f"Failed to enrich paper '{paper.id}' with Semantic Scholar: {e}")
                enriched_papers.append(paper)
        
        logger.info(f"Enriched {len(enriched_papers)} papers with Semantic Scholar data")
        return enriched_papers
    
    async def get_openalex_concepts(self, papers: List[PaperMetadata]) -> List[PaperMetadata]:
        """Add OpenAlex concepts to papers."""
        logger = get_run_logger()
        
        enriched_papers = []
        
        for paper in papers:
            try:
                # Search by title in OpenAlex
                search_url = f"https://api.openalex.org/works"
                params = {
                    "search": paper.title,
                    "filter": "publication_year:2022-2026",  # Recent papers
                    "select": "id,concepts,authorships",
                    "per_page": 1
                }
                
                async with self.session.get(search_url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        if data.get("results"):
                            result = data["results"][0]
                            concepts = result.get("concepts", [])
                            
                            # Extract high-relevance concepts (score > 0.1)
                            relevant_concepts = [
                                concept["display_name"] 
                                for concept in concepts 
                                if concept.get("score", 0) > 0.1
                            ]
                            paper.openalex_concepts = relevant_concepts
                
                enriched_papers.append(paper)
                
                # Rate limiting
                await asyncio.sleep(0.1)
                
            except Exception as e:
                logger.warning(f"Failed to add OpenAlex concepts for paper '{paper.id}': {e}")
                enriched_papers.append(paper)
        
        logger.info(f"Added OpenAlex concepts to {len(enriched_papers)} papers")
        return enriched_papers
    
    async def discover_emerging_concepts(self, domains: List[str]) -> List[str]:
        """Discover emerging concepts from OpenAlex for specific domains."""
        logger = get_run_logger()
        
        emerging_concepts = []
        
        for domain in domains:
            try:
                # Search for recent works in domain
                search_url = "https://api.openalex.org/works"
                params = {
                    "filter": f"concepts.display_name:{domain},publication_year:2023-2026",
                    "select": "concepts,cited_by_count",
                    "sort": "cited_by_count:desc",
                    "per_page": 50
                }
                
                async with self.session.get(search_url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        
                        # Extract and score concepts
                        concept_scores = {}
                        for work in data.get("results", []):
                            for concept in work.get("concepts", []):
                                concept_name = concept["display_name"]
                                score = concept.get("score", 0) * work.get("cited_by_count", 1)
                                
                                if concept_name not in concept_scores:
                                    concept_scores[concept_name] = 0
                                concept_scores[concept_name] += score
                        
                        # Get top emerging concepts
                        top_concepts = sorted(concept_scores.items(), 
                                            key=lambda x: x[1], reverse=True)[:10]
                        
                        emerging_concepts.extend([concept for concept, score in top_concepts 
                                             if concept.lower() != domain.lower()])
                
                # Rate limiting
                await asyncio.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Error discovering emerging concepts for domain '{domain}': {e}")
        
        # Remove duplicates and return top concepts
        unique_concepts = list(dict.fromkeys(emerging_concepts))  # Preserve order, remove duplicates
        logger.info(f"Discovered {len(unique_concepts)} emerging concepts across domains")
        
        return unique_concepts[:20]  # Limit to top 20
    
    def papers_to_dict(self, papers: List[PaperMetadata]) -> List[Dict[str, Any]]:
        """Convert PaperMetadata objects to dictionaries."""
        return [
            {
                "id": paper.id,
                "title": paper.title,
                "authors": paper.authors,
                "abstract": paper.abstract,
                "published": paper.published.isoformat(),
                "categories": paper.categories,
                "doi": paper.doi,
                "citation_count": paper.citation_count,
                "influential_citation_count": paper.influential_citation_count,
                "openalex_concepts": paper.openalex_concepts,
                "mathematical_relevance_score": paper.mathematical_relevance_score,
                "domains": paper.domains
            }
            for paper in papers
        ]


@task(
    retries=3,
    retry_delay_seconds=60,
    persist_result=True
)
async def run_literature_enrichment(
    config: Dict[str, Any],
    curriculum_version: str = "v2"
) -> Dict[str, Any]:
    """Main Prefect task for literature enrichment."""
    logger = get_run_logger()
    
    try:
        domains = config["curriculum_versions"][curriculum_version]["domains"]
        max_papers_per_domain = config["curriculum_versions"][curriculum_version]["max_source_per_stage"]
        
        async with LiteratureEnrichmentPipeline(config) as pipeline:
            logger.info(f"Starting literature enrichment for {len(domains)} domains")
            
            # Search arXiv for each domain
            all_papers = []
            for domain in domains:
                logger.info(f"Searching for papers in domain: {domain}")
                papers = await pipeline.search_arxiv_by_domain(
                    domain, max_results=max_papers_per_domain
                )
                all_papers.extend(papers)
                logger.info(f"Found {len(papers)} papers for domain '{domain}'")
            
            # Remove duplicates across domains
            seen_ids = set()
            unique_papers = []
            for paper in all_papers:
                if paper.id not in seen_ids:
                    seen_ids.add(paper.id)
                    unique_papers.append(paper)
            
            logger.info(f"Total unique papers across all domains: {len(unique_papers)}")
            
            # Enrich with Semantic Scholar
            logger.info("Enriching papers with Semantic Scholar data")
            enriched_papers = await pipeline.enrich_with_semantic_scholar(unique_papers)
            
            # Add OpenAlex concepts
            logger.info("Adding OpenAlex concepts")
            final_papers = await pipeline.get_openalex_concepts(enriched_papers)
            
            # Discover emerging concepts
            logger.info("Discovering emerging concepts")
            emerging_concepts = await pipeline.discover_emerging_concepts(domains)
            
            # Convert to dictionary format
            papers_dict = pipeline.papers_to_dict(final_papers)
            
            # Create knowledge base entry
            knowledge_base_entry = {
                "timestamp": datetime.now().isoformat(),
                "curriculum_version": curriculum_version,
                "domains": domains,
                "total_papers": len(papers_dict),
                "papers": papers_dict,
                "emerging_concepts": emerging_concepts,
                "statistics": {
                    "average_citation_count": sum(p["citation_count"] for p in papers_dict) / len(papers_dict) if papers_dict else 0,
                    "average_influential_citation_count": sum(p["influential_citation_count"] for p in papers_dict) / len(papers_dict) if papers_dict else 0,
                    "average_mathematical_relevance": sum(p["mathematical_relevance_score"] for p in papers_dict) / len(papers_dict) if papers_dict else 0,
                    "domains_distribution": {}
                }
            }
            
            # Calculate domain distribution
            for paper in papers_dict:
                for domain in paper["domains"]:
                    if domain not in knowledge_base_entry["statistics"]["domains_distribution"]:
                        knowledge_base_entry["statistics"]["domains_distribution"][domain] = 0
                    knowledge_base_entry["statistics"]["domains_distribution"][domain] += 1
            
            # Save knowledge base
            timestamp = int(datetime.now().timestamp())
            knowledge_file = Path(f"knowledge_base/literature_enrichment_{curriculum_version}_{timestamp}.json")
            knowledge_file.parent.mkdir(exist_ok=True)
            
            with open(knowledge_file, 'w') as f:
                json.dump(knowledge_base_entry, f, indent=2)
            
            logger.info(f"Literature enrichment completed. Saved {len(papers_dict)} papers to {knowledge_file}")
            
            return {
                "success": True,
                "knowledge_file": str(knowledge_file),
                "total_papers": len(papers_dict),
                "domains": domains,
                "emerging_concepts": len(emerging_concepts),
                "statistics": knowledge_base_entry["statistics"]
            }
            
    except Exception as e:
        logger.error(f"Literature enrichment failed: {e}")
        raise


@task(
    retries=2,
    retry_delay_seconds=30
)
async def merge_knowledge_bases(
    base_knowledge: Optional[str],
    new_knowledge: str
) -> Dict[str, Any]:
    """Merge new knowledge with existing knowledge base."""
    logger = get_run_logger()
    
    try:
        # Load new knowledge
        new_file = Path(new_knowledge)
        if not new_file.exists():
            raise FileNotFoundError(f"New knowledge file not found: {new_knowledge}")
        
        with open(new_file, 'r') as f:
            new_data = json.load(f)
        
        # Load base knowledge if provided
        base_data = {}
        if base_knowledge and Path(base_knowledge).exists():
            with open(base_knowledge, 'r') as f:
                base_data = json.load(f)
        
        # Merge papers (avoiding duplicates)
        existing_paper_ids = set()
        if "papers" in base_data:
            existing_paper_ids = set(p["id"] for p in base_data["papers"])
        
        # Add only new papers
        new_papers = [p for p in new_data["papers"] if p["id"] not in existing_paper_ids]
        
        # Merge knowledge bases
        merged_knowledge = {
            "last_updated": datetime.now().isoformat(),
            "base_knowledge": base_knowledge,
            "new_knowledge": new_knowledge,
            "total_papers": len(base_data.get("papers", [])) + len(new_papers),
            "new_papers_added": len(new_papers),
            "papers": base_data.get("papers", []) + new_papers,
            "emerging_concepts": new_data.get("emerging_concepts", []),
            "domains": list(set(
                base_data.get("domains", []) + new_data.get("domains", [])
            )),
            "statistics": {
                "base_papers": len(base_data.get("papers", [])),
                "new_papers": len(new_papers),
                "merged_statistics": {
                    "total_domains": len(set(
                        base_data.get("domains", []) + new_data.get("domains", [])
                    )),
                    "latest_enrichment": new_data.get("timestamp")
                }
            }
        }
        
        # Save merged knowledge base
        timestamp = int(datetime.now().timestamp())
        merged_file = Path(f"knowledge_base/merged_knowledge_{timestamp}.json")
        
        with open(merged_file, 'w') as f:
            json.dump(merged_knowledge, f, indent=2)
        
        logger.info(f"Merged knowledge base saved to {merged_file}")
        logger.info(f"Added {len(new_papers)} new papers to knowledge base")
        
        return {
            "success": True,
            "merged_file": str(merged_file),
            "total_papers": merged_knowledge["total_papers"],
            "new_papers_added": len(new_papers)
        }
        
    except Exception as e:
        logger.error(f"Knowledge base merging failed: {e}")
        raise