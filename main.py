'''crewai==0.150.0 & crewai-tools==0.58.0 前提の Webアプリ開発 CrewFactory 実装例 (Custom Manager Agent)'''
from __future__ import annotations
import json, uuid, textwrap
from pathlib import Path

from langchain_community.llms import Ollama
from crewai import Agent, Crew, Task, Process
# crewai-tools 0.58.0 の主要ツール
from crewai_tools import (
    PythonTool, ShellTool, GitTool, RESTClientTool,
    FileWriteTool, DBClientTool, AuthTool, TemplateTool,
    LoggingTool, TestingTool, DockerTool
)

# Manager LLM 設定
MANAGER_LLM = "gpt-4o"

llm = Ollama(
  model="ollama/gemma3:4b",
  base_url="http://ubuntu.local:11434"  # LAN内に立てたサーバーURLを指定
)

def build_webapp_crew(
    project_dir: Path,
    repo_url: str | None = None
) -> Crew:
    project_dir.mkdir(parents=True, exist_ok=True)

    # カスタム Manager Agent (Orchestrator)
    manager_agent = Agent(
        role="Orchestrator",
        llm_model=llm,
        backstory="プロジェクトオーケストレータ",
        goal=textwrap.dedent("""
            要件定義に基づき、各ステップ（環境準備 → バックエンド → フロント → テスト → デプロイ）
            を適切なエージェントに割り振り、
            全体の進捗と品質を管理してください。
        """),
        allow_delegation=True,
        verbose=True,
        tools=[TemplateTool(), FileWriteTool(), LoggingTool()]
    )

    # Backend Coder
    backend_coder = Agent(
        role="BackendCoder",
        llm_model=llm,
        backstory="Pythonエンジニア10年",
        goal="FastAPI + SQLAlchemy ベースの API サーバー実装を行う",
        verbose=True,
        tools=[PythonTool(), DBClientTool(), ShellTool(), FileWriteTool(), GitTool()]
    )

    # Frontend Coder
    frontend_coder = Agent(
        role="FrontendCoder",
        llm_model=llm,
        backstory="フロントエンドエンジニア",
        goal="React + Tailwind CSS を用いた UI コンポーネントを実装する",
        verbose=True,
        tools=[ShellTool(), FileWriteTool(), GitTool(), RESTClientTool()]
    )

    # Tester
    tester = Agent(
        role="Tester",
        llm_model=llm,
        backstory="QAエンジニア",
        goal="ユニットテストと E2E テストを作成・実行し、カバレッジレポートを生成する",
        verbose=True,
        tools=[TestingTool(), ShellTool(), LoggingTool()]
    )

    # Deployer
    deployer = Agent(
        role="Deployer",
        llm_model=llm,
        backstory="DevOpsエンジニア",
        goal="Docker化と CI/CD パイプライン（GitHub Actions）を構築する",
        verbose=True,
        tools=[DockerTool(), GitTool(), ShellTool(), RESTClientTool()]
    )

    # タスク定義
    tasks = [
        Task(
            description="プロジェクト構成と技術選定、マイルストーンを一覧化してください。",
            expected_output="マイルストーン と タスク一覧を返す"
        ),
        Task(
            description="FastAPI プロジェクトを scaffold し、DB モデルと CRUD API を実装してください。",
            expected_output="app ディレクトリ に API コード完了"
        ),
        Task(
            description="React アプリを scaffold し、ダッシュボード UI と CSV アップロード画面を実装してください。",
            expected_output="src ディレクトリ に React コンポーネント完了"
        ),
        Task(
            description="バックエンドとフロントエンドのテストを追加し、カバレッジレポートを生成してください。",
            expected_output="テストレポート と カバレッジファイルを返す"
        ),
        Task(
            description="Dockerfile と docker-compose.yml を生成し、GitHub Actions ワークフローを作成してください。",
            expected_output="CI/CD と コンテナ設定ファイル完了"
        )
    ]

    # Crew の作成 (階層的プロセス、カスタム manager_agent を指定)
    return Crew(
        agents=[backend_coder, frontend_coder, tester, deployer],
        tasks=tasks,
        manager_agent=manager_agent,
        process=Process.hierarchical
    )

# 使い方例:
crew = build_webapp_crew(Path("./shiwake_webapp"), repo_url="https://github.com/your/repo.git")
crew.kickoff()
