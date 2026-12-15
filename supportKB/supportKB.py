import chromadb
from datetime import datetime


class SupportKB:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./support_kb")
        self.collection = self.client.get_or_create_collection(
            name="articles",
            metadata={"description": "Customer support knowledge base"}
        )

    def add_article(self, title, content, category, tags):
        """Add support article"""
        doc_id = f"article_{datetime.now().timestamp()}"
        # Combine title and content for better search
        full_text = f"{title}. {content}"
        self.collection.add(
            documents=[full_text],
            ids=[doc_id],
            metadatas=[{
                "title": title,
                "category": category,
                "tags": ",".join(tags),
                "added_date": datetime.now().isoformat()
            }]
        )
        return doc_id

    def search_articles(self, query, category=None, top_k=5):
        """Search knowledge base"""
        # Build filter
        where_filter = None
        if category:
            where_filter = {"category": category}
        # Search
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where_filter
        )
        # Format
        articles = []
        for i in range(len(results['ids'][0])):
            articles.append({
                'id': results['ids'][0][i],
                'title': results['metadatas'][0][i]['title'],
                'content': results['documents'][0][i],
                'category': results['metadatas'][0][i]['category'],
                'relevance_score': 1 - results['distances'][0][i],
                'tags': results['metadatas'][0][i]['tags'].split(',')
            })
        return articles


# Load sample articles
kb = SupportKB()
articles_data = [
    {
        "title": "How to Reset Password",
        "content": "To reset your password, click 'Forgot Password' on the login page...",
        "category": "account",
        "tags": ["password", "login", "security"]
    },
    {
        "title": "Troubleshooting Login Issues",
        "content": "If you can't log in, first check your internet connection...",
        "category": "account",
        "tags": ["login", "troubleshooting"]
    },
    {
        "title": "Understanding Your Bill",
        "content": "Your monthly bill includes subscription fees, usage charges...",
        "category": "billing",
        "tags": ["billing", "payment", "invoice"]
    }
]

# Add articles
for article in articles_data:
    kb.add_article(**article)


# User searches
user_query = "I can't access my account"
results = kb.search_articles(
    query=user_query,
    category="account",  # Filter to account-related
    top_k=3
)

print(f"Query: {user_query}\n")

for i, article in enumerate(results, 1):
    print(f"{i}. {article['title']}")
    print(f" Category: {article['category']}")
    print(f" Relevance: {article['relevance_score']:.2%}")
    print(f" Tags: {', '.join(article['tags'])}\n")
