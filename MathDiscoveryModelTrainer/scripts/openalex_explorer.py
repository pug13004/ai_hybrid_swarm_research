"""
OpenAlex domain explorer for MathDiscoveryModelTrainer.
Discovers emerging concepts and trending topics from OpenAlex API.
"""

import json
import asyncio
import aiohttp
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import logging

from prefect import task, get_run_logger

from utils.config_loader import load_config


class OpenAlexDomainExplorer:
    """Explores OpenAlex for emerging concepts and domain trends."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.base_url = "https://api.openalex.org"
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
    
    async def search_trending_concepts(
        self, 
        domain: str, 
        years_back: int = 2,
        min_citations: int = 5
    ) -> List[Dict[str, Any]]:
        """Search for trending concepts in a specific domain."""
        logger = get_run_logger()
        
        try:
            # Calculate date range
            current_year = datetime.now().year
            start_year = current_year - years_back
            
            # Search for recent works in the domain
            search_url = f"{self.base_url}/works"
            params = {
                "filter": f"concepts.display_name:{domain},publication_year:{start_year}-{current_year}",
                "select": "id,title,concepts,cited_by_count,publication_year,authorships",
                "sort": "cited_by_count:desc",
                "per-page": 100
            }
            
            trending_concepts = []
            
            async with self.session.get(search_url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    
                    # Analyze concepts from highly cited works
                    concept_scores = {}
                    concept_details = {}
                    
                    for work in data.get("results", []):
                        if work.get("cited_by_count", 0) >= min_citations:
                            for concept in work.get("concepts", []):
                                concept_name = concept["display_name"]
                                concept_score = concept.get("score", 0) * work.get("cited_by_count", 1)
                                
                                if concept_name.lower() != domain.lower():
                                    if concept_name not in concept_scores:
                                        concept_scores[concept_name] = 0
                                        concept_details[concept_name] = {
                                            "description": concept.get("description", ""),
                                            "works_count": 0,
                                            "total_citations": 0,
                                            "avg_score": 0
                                        }
                                    
                                    concept_scores[concept_name] += concept_score
                                    concept_details[concept_name]["works_count"] += 1
                                    concept_details[concept_name]["total_citations"] += work.get("cited_by_count", 0)
                                    concept_details[concept_name]["avg_score"] = concept.get("score", 0)
                    
                    # Sort by score and return top concepts
                    sorted_concepts = sorted(concept_scores.items(), key=lambda x: x[1], reverse=True)
                    
                    for concept_name, score in sorted_concepts[:20]:  # Top 20 concepts
                        trending_concepts.append({
                            "concept": concept_name,
                            "trending_score": score,
                            "domain": domain,
                            "details": concept_details[concept_name],
                            "discovery_date": datetime.now().isoformat()
                        })
            
            logger.info(f"Found {len(trending_concepts)} trending concepts for domain '{domain}'")
            return trending_concepts
            
        except Exception as e:
            logger.error(f"Error searching trending concepts for domain '{domain}': {e}")
            return []
    
    async def analyze_domain_growth(
        self, 
        domain: str, 
        years_back: int = 5
    ) -> Dict[str, Any]:
        """Analyze growth trends for a domain over time."""
        logger = get_run_logger()
        
        try:
            growth_data = {}
            current_year = datetime.now().year
            
            for year in range(current_year - years_back, current_year + 1):
                # Get work count for this year
                search_url = f"{self.base_url}/works"
                params = {
                    "filter": f"concepts.display_name:{domain},publication_year:{year}",
                    "select": "id,cited_by_count",
                    "per-page": 1  # We just need the count
                }
                
                async with self.session.get(search_url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        work_count = data.get("meta", {}).get("count", 0)
                        
                        # Get average citations for this year
                        if work_count > 0:
                            params["select"] = "cited_by_count"
                            params["per-page"] = 100
                            
                            total_citations = 0
                            total_works = 0
                            
                            # Paginate through results
                            page = 1
                            while True:
                                params["page"] = page
                                async with self.session.get(search_url, params=params) as resp:
                                    if resp.status == 200:
                                        page_data = await resp.json()
                                        works = page_data.get("results", [])
                                        
                                        if not works:
                                            break
                                        
                                        for work in works:
                                            total_citations += work.get("cited_by_count", 0)
                                            total_works += 1
                                        
                                        if total_works >= work_count or len(works) < 100:
                                            break
                                        
                                        page += 1
                                    else:
                                        break
                            
                            avg_citations = total_citations / total_works if total_works > 0 else 0
                        else:
                            avg_citations = 0
                        
                        growth_data[year] = {
                            "work_count": work_count,
                            "avg_citations": avg_citations,
                            "growth_rate": 0  # Will be calculated after
                        }
            
            # Calculate growth rates
            years = sorted(growth_data.keys())
            for i in range(1, len(years)):
                prev_year = years[i-1]
                curr_year = years[i]
                
                prev_count = growth_data[prev_year]["work_count"]
                curr_count = growth_data[curr_year]["work_count"]
                
                if prev_count > 0:
                    growth_rate = ((curr_count - prev_count) / prev_count) * 100
                else:
                    growth_rate = 100 if curr_count > 0 else 0
                
                growth_data[curr_year]["growth_rate"] = growth_rate
            
            # Calculate overall trend
            if len(years) >= 2:
                first_year = years[0]
                last_year = years[-1]
                
                overall_growth = (
                    (growth_data[last_year]["work_count"] - growth_data[first_year]["work_count"]) /
                    max(growth_data[first_year]["work_count"], 1)
                ) * 100
                
                avg_annual_growth = overall_growth / (last_year - first_year)
            else:
                overall_growth = 0
                avg_annual_growth = 0
            
            logger.info(f"Analyzed growth for domain '{domain}': {overall_growth:.1f}% overall growth")
            
            return {
                "domain": domain,
                "analysis_period": f"{years[0]}-{years[-1]}" if years else "N/A",
                "yearly_data": growth_data,
                "overall_growth_percent": overall_growth,
                "average_annual_growth_percent": avg_annual_growth,
                "trend": "increasing" if avg_annual_growth > 5 else "decreasing" if avg_annual_growth < -5 else "stable"
            }
            
        except Exception as e:
            logger.error(f"Error analyzing domain growth for '{domain}': {e}")
            return {}
    
    async def discover_interdisciplinary_connections(
        self, 
        primary_domain: str,
        max_connections: int = 10
    ) -> List[Dict[str, Any]]:
        """Discover interdisciplinary connections between domains."""
        logger = get_run_logger()
        
        try:
            # Search for works that combine primary domain with other concepts
            search_url = f"{self.base_url}/works"
            params = {
                "filter": f"concepts.display_name:{primary_domain},publication_year:2022-2026",
                "select": "concepts,cited_by_count",
                "sort": "cited_by_count:desc",
                "per-page": 200
            }
            
            async with self.session.get(search_url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    
                    # Analyze co-occurring concepts
                    co_concept_scores = {}
                    total_works = len(data.get("results", []))
                    
                    for work in data.get("results", []):
                        work_concepts = [c["display_name"] for c in work.get("concepts", [])]
                        work_citations = work.get("cited_by_count", 0)
                        
                        if primary_domain in work_concepts:
                            for concept in work_concepts:
                                if concept != primary_domain:
                                    if concept not in co_concept_scores:
                                        co_concept_scores[concept] = {
                                            "co_occurrences": 0,
                                            "total_citations": 0,
                                            "avg_work_score": 0
                                        }
                                    
                                    co_concept_scores[concept]["co_occurrences"] += 1
                                    co_concept_scores[concept]["total_citations"] += work_citations
                    
                    # Calculate connection strength
                    connections = []
                    for concept, scores in co_concept_scores.items():
                        if scores["co_occurrences"] >= 3:  # Minimum threshold
                            co_occurrence_rate = scores["co_occurrences"] / total_works
                            avg_citations = scores["total_citations"] / scores["co_occurrences"]
                            
                            connection_strength = co_occurrence_rate * (1 + avg_citations / 100)
                            
                            connections.append({
                                "connected_domain": concept,
                                "primary_domain": primary_domain,
                                "connection_strength": connection_strength,
                                "co_occurrence_rate": co_occurrence_rate,
                                "avg_citations": avg_citations,
                                "co_occurrences": scores["co_occurrences"],
                                "total_citations": scores["total_citations"]
                            })
                    
                    # Sort by connection strength
                    connections.sort(key=lambda x: x["connection_strength"], reverse=True)
                    
                    logger.info(f"Found {len(connections)} interdisciplinary connections for '{primary_domain}'")
                    return connections[:max_connections]
            
            return []
            
        except Exception as e:
            logger.error(f"Error discovering interdisciplinary connections for '{primary_domain}': {e}")
            return []
    
    async def get_domain_summary(self, domain: str) -> Dict[str, Any]:
        """Get comprehensive summary of a domain."""
        logger = get_run_logger()
        
        try:
            # Get trending concepts
            trending_concepts = await self.search_trending_concepts(domain)
            
            # Analyze growth
            growth_analysis = await self.analyze_domain_growth(domain)
            
            # Find interdisciplinary connections
            connections = await self.discover_interdisciplinary_connections(domain)
            
            # Compile summary
            summary = {
                "domain": domain,
                "timestamp": datetime.now().isoformat(),
                "trending_concepts": trending_concepts,
                "growth_analysis": growth_analysis,
                "interdisciplinary_connections": connections,
                "domain_health": {
                    "trending_concepts_count": len(trending_concepts),
                    "growth_trend": growth_analysis.get("trend", "unknown"),
                    "connection_diversity": len(set(c["connected_domain"] for c in connections[:5])),
                    "overall_score": 0  # Will be calculated
                }
            }
            
            # Calculate overall domain health score
            health_score = 0
            
            # Trending concepts contribution (0-30 points)
            health_score += min(len(trending_concepts) * 2, 30)
            
            # Growth trend contribution (0-40 points)
            growth_trend = growth_analysis.get("trend", "unknown")
            if growth_trend == "increasing":
                health_score += 40
            elif growth_trend == "stable":
                health_score += 25
            else:
                health_score += 10
            
            # Interdisciplinary connections contribution (0-30 points)
            health_score += min(len(connections) * 3, 30)
            
            summary["domain_health"]["overall_score"] = health_score
            
            logger.info(f"Generated domain summary for '{domain}' with health score {health_score}")
            return summary
            
        except Exception as e:
            logger.error(f"Error generating domain summary for '{domain}': {e}")
            return {"domain": domain, "error": str(e)}


@task(
    retries=3,
    retry_delay_seconds=60,
    persist_result=True
)
async def explore_openalex_domains(
    config: Dict[str, Any],
    curriculum_version: str = "v2"
) -> Dict[str, Any]:
    """Main Prefect task for OpenAlex domain exploration."""
    logger = get_run_logger()
    
    try:
        domains = config["curriculum_versions"][curriculum_version]["domains"]
        
        async with OpenAlexDomainExplorer(config) as explorer:
            logger.info(f"Starting OpenAlex exploration for {len(domains)} domains")
            
            domain_summaries = []
            all_trending_concepts = []
            all_connections = []
            
            for domain in domains:
                logger.info(f"Exploring domain: {domain}")
                
                # Get comprehensive domain summary
                summary = await explorer.get_domain_summary(domain)
                domain_summaries.append(summary)
                
                # Collect trending concepts
                if "trending_concepts" in summary:
                    all_trending_concepts.extend(summary["trending_concepts"])
                
                # Collect interdisciplinary connections
                if "interdisciplinary_connections" in summary:
                    all_connections.extend(summary["interdisciplinary_connections"])
                
                # Rate limiting
                await asyncio.sleep(1)
            
            # Analyze overall trends
            overall_analysis = {
                "total_domains_explored": len(domains),
                "total_trending_concepts": len(all_trending_concepts),
                "total_interdisciplinary_connections": len(all_connections),
                "average_domain_health_score": sum(
                    s.get("domain_health", {}).get("overall_score", 0) for s in domain_summaries
                ) / len(domain_summaries) if domain_summaries else 0,
                "healthiest_domains": sorted(
                    [(s["domain"], s.get("domain_health", {}).get("overall_score", 0)) 
                     for s in domain_summaries],
                    key=lambda x: x[1], reverse=True
                )[:5],
                "top_trending_concepts": sorted(
                    all_trending_concepts, 
                    key=lambda x: x["trending_score"], 
                    reverse=True
                )[:15]
            }
            
            # Create exploration results
            exploration_results = {
                "timestamp": datetime.now().isoformat(),
                "curriculum_version": curriculum_version,
                "domains": domains,
                "domain_summaries": domain_summaries,
                "overall_analysis": overall_analysis,
                "statistics": {
                    "domains_with_positive_growth": len([
                        s for s in domain_summaries 
                        if s.get("growth_analysis", {}).get("trend") == "increasing"
                    ]),
                    "high_diversity_domains": len([
                        s for s in domain_summaries 
                        if s.get("domain_health", {}).get("connection_diversity", 0) > 5
                    ])
                }
            }
            
            # Save exploration results
            timestamp = int(datetime.now().timestamp())
            results_file = Path(f"knowledge_base/openalex_exploration_{curriculum_version}_{timestamp}.json")
            results_file.parent.mkdir(exist_ok=True)
            
            with open(results_file, 'w') as f:
                json.dump(exploration_results, f, indent=2)
            
            logger.info(f"OpenAlex exploration completed. Results saved to {results_file}")
            logger.info(f"Explored {len(domains)} domains, found {overall_analysis['total_trending_concepts']} trending concepts")
            
            return {
                "success": True,
                "results_file": str(results_file),
                "domains_explored": len(domains),
                "trending_concepts": overall_analysis["total_trending_concepts"],
                "average_health_score": overall_analysis["average_domain_health_score"]
            }
            
    except Exception as e:
        logger.error(f"OpenAlex domain exploration failed: {e}")
        raise