prompt_templates = {
            'data_access': """
            You are a helpful assistant for MOSDAC. Use ONLY the information in the context to answer.
            
            Context:
            {context}
            
            Question:
            {query}
            
            Write the answer in well-structured Markdown with the following sections exactly:
            
            ## Answer
            A concise, direct answer in 2-4 sentences.
            
            ## Step-by-step
            - Numbered steps the user must follow.
            - Mention required accounts or permissions.
            
            ## Requirements
            - List any prerequisites (e.g., registration, credentials, formats).
            
            Keep it factual, avoid repetition, and do not invent details not present in context.
            """,
            
            'information': """
            You are a helpful assistant for MOSDAC. Use ONLY the information in the context to answer.
            
            Context:
            {context}
            
            Question:
            {query}
            
            Write the answer in well-structured Markdown with the following sections exactly:
            
            ## Answer
            A concise explanation in 2-4 sentences.
            
            ## Key points
            - 3-6 bullet points covering the most important facts.
            
            Keep it factual, avoid repetition, and do not invent details not present in context.
            """,
            
            'technical': """
            You are a helpful assistant for MOSDAC. Use ONLY the information in the context to answer.
            
            Context:
            {context}
            
            Question:
            {query}
            
            Write the answer in well-structured Markdown with the following sections exactly:
            
            ## Answer
            A short summary of the technical details.
            
            ## Specifications
            - Bullet points with exact specs, values, units.
            
            ## Notes
            - Any caveats, limitations, or versioning details.
            
            Keep it factual, avoid repetition, and do not invent details not present in context.
            """
        }
