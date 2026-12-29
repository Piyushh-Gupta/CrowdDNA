import os

def test_documentation_exists():
    required_docs = [
        "docs/contributing/TEAM.md",
        "docs/getting-started/ONBOARDING.md",
        "docs/contributing/ENGINEERING_WORKFLOW.md",
        "docs/contributing/OWNERSHIP.md",
        "docs/contributing/CODE_REVIEW.md",
        "docs/contributing/BRANCHING.md",
        "docs/contributing/CONTRIBUTOR_CHECKLIST.md",
        "docs/contributing/TASK_ASSIGNMENT.md",
        "docs/contributing/PROJECT_MANAGEMENT.md",
        "docs/contributing/GITHUB_PROJECT_SETUP.md",
        "docs/contributing/DEFINITION_OF_DONE.md",
        "docs/adr/ADR-0003-multi-contributor-workflow.md",
        "docs/project/ROADMAP.md",
        "CODEOWNERS"
    ]
    for doc in required_docs:
        assert os.path.exists(doc), f"Missing required document: {doc}"

def test_ownership_exists():
    with open("docs/contributing/OWNERSHIP.md", "r", encoding="utf-8") as f:
        content = f.read()
        assert "Technical Lead: Piyush Gupta" in content
        assert "Core Contributor: Aayushi" in content

def test_adr_numbering():
    with open("docs/adr/ADR-0003-multi-contributor-workflow.md", "r", encoding="utf-8") as f:
        content = f.read()
        assert "ADR 0003" in content

def test_markdown_links():
    # Simple check for markdown link structure in workflow
    with open("docs/contributing/ENGINEERING_WORKFLOW.md", "r", encoding="utf-8") as f:
        content = f.read()
        assert "```mermaid" in content
        assert "Idea --> Issue" in content

def test_required_sections():
    with open("docs/getting-started/ONBOARDING.md", "r", encoding="utf-8") as f:
        content = f.read()
        assert "## Setup" in content
        assert "## First Contribution Walkthrough" in content

def test_roadmap_release_gates():
    with open("docs/project/ROADMAP.md", "r", encoding="utf-8") as f:
        content = f.read()
        assert "M10" in content
        assert "M11" in content
        assert "## Release gates" in content

def test_historical_roadmap_ownership():
    with open("docs/archive/INITIAL_ROADMAP.md", "r", encoding="utf-8") as f:
        content = f.read()
        assert "**Owner**:" in content
        assert "**Reviewer**:" in content


def test_definition_of_done_presence():
    with open("docs/contributing/DEFINITION_OF_DONE.md", "r", encoding="utf-8") as f:
        content = f.read()
        assert "Ruff passes" in content
        assert "Tests pass" in content
        assert "Reviewer approval" in content

def test_github_documentation_presence():
    assert os.path.exists(".github/ISSUE_TEMPLATE/feature_request.md")
    assert os.path.exists(".github/ISSUE_TEMPLATE/bug_report.md")
    assert os.path.exists(".github/PULL_REQUEST_TEMPLATE.md")
