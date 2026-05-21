# loader.py
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
from langchain_core.documents import Document

def extract_video_id(url: str) -> str:
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    elif "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]
    else:
        raise ValueError(f"Could not extract video ID from: {url}")

def get_transcript(video_url: str) -> list[Document]:
    video_id = extract_video_id(video_url)
    print(f"Fetching transcript for video ID: {video_id}")

    try:
        ytt_api = YouTubeTranscriptApi()
        transcript = ytt_api.fetch(video_id)
    except TranscriptsDisabled:
        raise ValueError("This video has transcripts disabled.")
    except NoTranscriptFound:
        raise ValueError("No transcript found for this video.")

    chunk_size = 10
    documents = []

    for i in range(0, len(transcript), chunk_size):
        chunk = transcript[i:i + chunk_size]

        text = " ".join([entry.text for entry in chunk])

        start_time = chunk[0].start
        minutes = int(start_time // 60)
        seconds = int(start_time % 60)
        timestamp = f"{minutes:02d}:{seconds:02d}"

        timestamp_url = f"https://youtube.com/watch?v={video_id}&t={int(start_time)}s"

        documents.append(Document(
            page_content=text,
            metadata={
                "video_id": video_id,
                "video_url": video_url,
                "timestamp": timestamp,
                "timestamp_url": timestamp_url,
                "start_seconds": start_time
            }
        ))

    print(f"Created {len(documents)} transcript chunks")
    return documents

if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=aircAruvnKk"
    docs = get_transcript(url)
    print(f"\nFirst chunk:")
    print(f"Timestamp: {docs[0].metadata['timestamp']}")
    print(f"Text: {docs[0].page_content[:200]}")
    print(f"Jump link: {docs[0].metadata['timestamp_url']}")