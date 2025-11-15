import utils.session
from  langchain_community.document_loaders import PyPDFLoader
import  os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from  langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()




class Pdf_embedder:
    def __init__(self,  path: str = None):

        self.path=path

        # text splitter
        self.rec_text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=20,
            separators=["\n\n", "\n", " ", ""] 
        )

        #  embedder
        self.embedding=OpenAIEmbeddings(
            model="text-embedding-3-large"
        )

        #  load  all the  pdf
        file_list=os.listdir(path)

        #  filter the  file  from it
        self.pdf_list=[pdf for pdf in file_list if pdf.endswith('.pdf')]

        print('pdf_list--->>',  self.pdf_list)

    def read_pdf(self,  pdf_name):
        """
        read the  pdf  content 
        """

        # make complete path
        complete_path=f"{self.path}/{pdf_name}"if self.path else  pdf_name
        print('Complete path-->>', complete_path)

        #  load the pdf
        loader=PyPDFLoader(complete_path)

        docs=loader.load()

        # print(docs)

        return docs
    
    #  split teh  data
    def text_spliter(self,  doc):
        chunks=self.rec_text_splitter.split_documents(doc)
        print(f"Total Chunks: {len(chunks)}")
        return chunks
    
    #  embed_data
    def embed_data(self, chunks= None, save_path='faiss_index'):
        try:
            if not chunks:
                return False
            print('Embedding  chunks')

            Vectorstore=FAISS.from_documents(chunks, self.embedding)

            #  save the  faiss index
            Vectorstore.save_local(save_path)
            print(f"FAISS index saved to: {save_path}")
            return True
        except Exception as e:
            print(f'Unable to create index for the {save_path} due to {str(e)}')
            return False
 
        
    

if __name__=="__main__":
    pdf_obj=Pdf_embedder()
    for  pdf_file in pdf_obj.pdf_list:
        print('data reading for:', pdf_file)
        pdf_doc=pdf_obj.read_pdf(pdf_file)
        chunks=pdf_obj.text_spliter(pdf_doc)
        pdf_obj.embed_data(chunks=chunks, save_path=f"{pdf_file.split('.pdf')[0]}_faiss_index")


