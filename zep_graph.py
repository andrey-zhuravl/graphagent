import asyncio
from datetime import datetime, timezone

from graphiti_core import Graphiti
from graphiti_core.driver.neo4j_driver import Neo4jDriver

from src.llm.CustomEmbeddingClient import CustomEmbeddingClient
from src.llm.CustomLLMClient import CustomLLMClient


def main():
    asyncio.run(run())


async def run():
    custom_llm = CustomLLMClient(url="http://192.168.1.12:8000", model="/model")
    custom_embed = CustomEmbeddingClient("http://192.168.1.12:1234")
    driver = Neo4jDriver(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="12345678",
        database='neo4j'
    )
    # создаем объект Graphiti
    graphiti = Graphiti(uri="neo4j://127.0.0.1:7687",
                        user="neo4j",
                        password="12345678",
                        graph_driver=driver,
                        llm_client=custom_llm,
                        embedder=custom_embed)

    await graphiti.add_episode(
        name="meeting_notes",  # Идентификатор эпизода
        episode_body="""
            Павел основал компанию TechAI в 2023 году. 
            Компания специализируется на разработке ИИ-решений для медицины.
            Павел работает вместе с Анной, которая ведущий ML-инженер.
            Они недавно завершили проект по диагностике заболеваний с точностью 95%.
            """,
        source_description="Заметки со встречи",  # Описание источника
        reference_time=datetime.now(timezone.utc),  # Время события
        group_id="company_techai"  # Изоляция данных по группам
    )

    # инициализация индексов/схем (Graphiti может автоматически инициализировать, но явно вызвать полезно)
    await graphiti.build_indices_and_constraints()

    print("✅ Graphiti успешно инициализирован!")

    # Важно: закрыть соединение после работы
    await graphiti.close()
    #
    # # добавим эпизод
    # res = await graphiti.ingest_episode(episode)
    # print("Ingest result:", res)
    #
    # # пример запроса: семантический поиск по тексту
    # query = "Где работает Андрей?"
    # hits = await graphiti.search(query, top_k=5)
    # print("Search hits:", hits)


if __name__ == "__main__":
    main()
