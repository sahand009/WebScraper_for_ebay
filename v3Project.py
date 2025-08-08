import tkinter as tk
from tkinter import ttk, messagebox
import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import random
import time
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import queue

# Selenium imports
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service



# Optimized eBay Scraper and Machine Learning Price Predictor

class Scraper:
    def __init__(self, use_selenium=True, headless=False):
        self.use_selenium = use_selenium
        self.headless = headless
        self.driver = None
        
        if self.use_selenium:
            self.setup_selenium()
        else:
            # Fallback to requests (original implementation)
            self.agents = [
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/15.1 Safari/605.1.15",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:91.0) Gecko/20100101 Firefox/91.0"
            ]
            self.session = requests.Session()
            self.session.headers.update({
                'User-Agent': random.choice(self.agents),
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
                'Accept-Encoding': 'gzip, deflate, br',
                'Connection': 'keep-alive',
                'Upgrade-Insecure-Requests': '1',
                'TE': 'Trailers'
            })

    def setup_selenium(self):
        """Setup Selenium WebDriver"""
        try:
            chrome_options = Options()
            
            # Configure for visibility or headless mode
            if self.headless:
                chrome_options.add_argument("--headless")
            else:
                # Keep browser visible to see the process
                chrome_options.add_argument("--start-maximized")
            
            # Add performance and stealth options
            chrome_options.add_argument("--disable-blink-features=AutomationControlled")
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)
            chrome_options.add_argument("--disable-extensions")
            chrome_options.add_argument("--no-sandbox")
            chrome_options.add_argument("--disable-dev-shm-usage")
            
            # Setup service with automatic driver management
            service = Service(ChromeDriverManager().install())
            
            # Create the driver
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            
            # Execute script to remove automation flags
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            
            print("✓ Selenium WebDriver initialized successfully!")
            
        except Exception as e:
            print(f"✗ Error setting up Selenium: {e}")
            print("Falling back to requests...")
            self.use_selenium = False

    def scrape_page_selenium(self, query, page):
        """Scrape a single page using Selenium"""
        try:
            # Construct eBay search URL
            url = f"https://www.ebay.com/sch/i.html?_nkw={query.replace(' ', '+')}&_pgn={page}"
            
            print(f"🌐 Navigating to: {url}")
            self.driver.get(url)
            
            # Wait for search results to load
            try:
                WebDriverWait(self.driver, 10).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, ".s-item"))
                )
                print("✓ Search results loaded successfully!")
            except TimeoutException:
                print("⚠️ Timeout waiting for search results")
                return []
            
            # Add a small delay to see the page
            time.sleep(2)
            
            # Get page source and parse with BeautifulSoup
            html = self.driver.page_source
            return self.parse_page(html)
            
        except Exception as e:
            print(f"✗ Error scraping page {page}: {str(e)}")
            return []

    def scrape_page(self, query, page):
        """Scrape a single page - uses Selenium if available, otherwise requests"""
        if self.use_selenium and self.driver:
            return self.scrape_page_selenium(query, page)
        else:
            return self.scrape_page_requests(query, page)

    def scrape_page_requests(self, query, page):
        """Scrape a single page with requests (fallback method)"""
        url = f"https://www.ebay.com/sch/i.html?_nkw={query.replace(' ', '+')}&_pgn={page}"
        
        for attempt in range(3):
            try:
                time.sleep(random.uniform(1.0, 2.5))
                self.session.headers.update({'User-Agent': random.choice(self.agents)})
                
                response = self.session.get(url, timeout=15)
                response.raise_for_status()
                
                if "signin.ebay.com" in response.url or "captcha" in response.text.lower():
                    raise requests.exceptions.RequestException("Captcha detected")
                
                return self.parse_page(response.text)
                
            except requests.exceptions.RequestException as e:
                if attempt == 2:
                    print(f"Error scraping page {page}: {str(e)}")
                    return []
                time.sleep(2 * (attempt + 1))
                continue
                
        return []

    def parse_page(self, html):
        """Parse HTML content and extract product data"""
        soup = BeautifulSoup(html, "html.parser")
        items = soup.select(".s-item")
        results = []
        
        for item in items:
            try:
                title_tag = item.select_one(".s-item__title")
                price_tag = item.select_one(".s-item__price")
                shipping_tag = item.select_one(".s-item__shipping, .s-item__freeXDays")
                condition_tag = item.select_one(".SECONDARY_INFO")
                link_tag = item.select_one("a.s-item__link")
                
                if not title_tag or "Shop on eBay" in title_tag.text:
                    continue
                
                title = title_tag.text.strip()
                price_text = price_tag.text.strip() if price_tag else "N/A"
                shipping = shipping_tag.text.strip() if shipping_tag else "N/A"
                condition = condition_tag.text.strip() if condition_tag else "N/A"
                link = link_tag["href"] if link_tag else "N/A"
                
                numeric_price = self.extract_price(price_text)
                
                results.append({
                    "Title": title,
                    "Price": price_text,
                    "NumericPrice": numeric_price,
                    "Shipping": shipping,
                    "Condition": condition,
                    "URL": link
                })
            except Exception as e:
                print(f"Error parsing item: {e}")
                continue
                
        return results

    def scrape(self, query, pages=1):
        """Scrape multiple pages"""
        if self.use_selenium and self.driver:
            # For Selenium, scrape pages sequentially to show the process
            results = []
            for page in range(1, pages + 1):
                print(f"📄 Scraping page {page} of {pages}...")
                page_results = self.scrape_page(query, page)
                results.extend(page_results)
                
                # Small delay between pages
                if page < pages:
                    time.sleep(1)
                    
            return results
        else:
            # For requests, use concurrent scraping
            with ThreadPoolExecutor(max_workers=min(4, pages)) as executor:
                futures = [executor.submit(self.scrape_page, query, page) for page in range(1, pages + 1)]
                results = []
                
                for future in as_completed(futures):
                    try:
                        page_results = future.result()
                        results.extend(page_results)
                    except Exception as e:
                        print(f"Error in scraping thread: {e}")
                        continue
                        
            return results

    def extract_price(self, price_text):
        """Extract numeric price from price text"""
        if not price_text or price_text == "N/A":
            return 0.0
        
        price_match = re.search(r'[\d,]+\.?\d*', price_text.replace(',', ''))
        if price_match:
            try:
                return float(price_match.group())
            except ValueError:
                return 0.0
        return 0.0

    def close(self):
        """Close the Selenium driver"""
        if self.driver:
            try:
                self.driver.quit()
                print("✓ Browser closed successfully!")
            except Exception as e:
                print(f"Error closing browser: {e}")
            self.driver = None
    

                                                              # Machine Learning Price Predictor

class MLPricePredictor:
    """Optimized ML price predictor with caching"""
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        self.scaler = StandardScaler()
        self.model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)  # Reduced estimators
        self.is_trained = False
        self.last_training_data_hash = None
        
    def extract_features(self, data):
        """Optimized feature extraction"""
        features = []
        titles = []
        
        for item in data:
            if item['NumericPrice'] > 0:
                titles.append(item['Title'])
                title_length = len(item['Title'])
                word_count = len(item['Title'].split())
                condition_score = self.get_condition_score(item['Condition'])
                shipping_cost = self.extract_shipping_cost(item['Shipping'])
                features.append([title_length, word_count, condition_score, shipping_cost])
        
        return np.array(features), titles
    
    def get_condition_score(self, condition):
        """Cached condition scoring"""
        condition = condition.lower()
        if 'new' in condition:
            return 5
        elif 'like new' in condition or 'excellent' in condition:
            return 4
        elif 'very good' in condition or 'good' in condition:
            return 3
        elif 'acceptable' in condition or 'fair' in condition:
            return 2
        elif 'poor' in condition or 'for parts' in condition:
            return 1
        return 3
    
    def extract_shipping_cost(self, shipping_text):
        """Optimized shipping cost extraction"""
        if not shipping_text or 'free' in shipping_text.lower():
            return 0.0
        
        price_match = re.search(r'[\d,]+\.?\d*', shipping_text.replace(',', ''))
        return float(price_match.group()) if price_match else 5.0
    
    def train(self, data):
        """Optimized training with data caching"""
        if len(data) < 10:
            raise ValueError("Need at least 10 items with valid prices to train the model")
        
        # Check if we can skip training (same data)
        current_hash = hash(tuple(sorted(item['Title'] for item in data if item['NumericPrice'] > 0)))
        if current_hash == self.last_training_data_hash and self.is_trained:
            return {"status": "skipped", "message": "Using cached model (same training data)"}
        
        basic_features, titles = self.extract_features(data)
        if len(basic_features) == 0:
            raise ValueError("No valid items found for training")
        
        # Process features in parallel
        with ThreadPoolExecutor() as executor:
            tfidf_future = executor.submit(self.vectorizer.fit_transform, titles)
            tfidf_features = tfidf_future.result().toarray()
        
        all_features = np.hstack([basic_features, tfidf_features])
        all_features = self.scaler.fit_transform(all_features)
        prices = np.array([item['NumericPrice'] for item in data if item['NumericPrice'] > 0])
        
        if len(all_features) > 5:
            X_train, X_test, y_train, y_test = train_test_split(
                all_features, prices, test_size=0.2, random_state=42)
            
            self.model.fit(X_train, y_train)
            y_pred = self.model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            self.is_trained = True
            self.last_training_data_hash = current_hash
            return {"MAE": mae, "R2": r2, "train_size": len(X_train), "test_size": len(X_test)}
        else:
            self.model.fit(all_features, prices)
            self.is_trained = True
            self.last_training_data_hash = current_hash
            return {"MAE": 0, "R2": 0, "train_size": len(all_features), "test_size": 0}
    
    def predict_price(self, title, condition="Good", shipping="Free"):
        """Optimized prediction"""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        title_length = len(title)
        word_count = len(title.split())
        condition_score = self.get_condition_score(condition)
        shipping_cost = self.extract_shipping_cost(shipping)
        
        basic_features = np.array([[title_length, word_count, condition_score, shipping_cost]])
        tfidf_features = self.vectorizer.transform([title]).toarray()
        all_features = np.hstack([basic_features, tfidf_features])
        all_features = self.scaler.transform(all_features)
        
        return max(0, self.model.predict(all_features)[0])
    
    def find_similar_products(self, title, data, top_n=5):
        """Optimized similarity search"""
        if not data:
            return []
        
        titles = [item['Title'] for item in data]
        all_titles = titles + [title]
        
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(all_titles)
        similarity_scores = cosine_similarity(tfidf_matrix[-1:], tfidf_matrix[:-1]).flatten()
        similar_indices = similarity_scores.argsort()[-top_n:][::-1]
        
        return [{
            'product': data[idx],
            'similarity': similarity_scores[idx]
        } for idx in similar_indices if similarity_scores[idx] > 0.1]

class Table:
    """Optimized table display"""
    def __init__(self, tree):
        self.tree = tree
        self.data = []
        self.sort_column = None
        self.sort_reverse = False
        self.displayed_items = set()  # Track displayed items to avoid duplicates

    def update(self, data):
        """Update with new data while preserving existing items"""
        new_items = [item for item in data if item['Title'] not in self.displayed_items]
        self.data.extend(new_items)
        self.displayed_items.update(item['Title'] for item in new_items)
        self.refresh_display()

    def refresh_display(self):
        """Optimized display refresh"""
        if not self.tree.winfo_exists():
            return
            
        # Clear and repopulate (more efficient than individual updates)
        self.tree.delete(*self.tree.get_children())
        
        for item in self.data:
            price_display = f"${item['NumericPrice']:.2f}" if item['NumericPrice'] > 0 else item['Price']
            self.tree.insert("", "end", values=(
                item["Title"], 
                price_display, 
                item["Shipping"], 
                item["Condition"]
            ))

    def sort_by_column(self, column):
        """Optimized sorting"""
        if self.sort_column == column:
            self.sort_reverse = not self.sort_reverse
        else:
            self.sort_column = column
            self.sort_reverse = False

        sort_key = {
            "Title": lambda x: x["Title"].lower(),
            "Price": lambda x: x["NumericPrice"],
            "Shipping": lambda x: x["Shipping"].lower(),
            "Condition": lambda x: x["Condition"].lower()
        }.get(column, lambda x: x["Title"].lower())

        self.data.sort(key=sort_key, reverse=self.sort_reverse)
        self.refresh_display()

class App:
    """Main application with optimized performance"""
    def __init__(self, root):
        self.scraper = None  # Will be initialized when needed
        self.predictor = MLPricePredictor()
        self.root = root
        self.root.title("eBay Scraper with ML Price Prediction - Selenium Mode")
        self.root.geometry("1200x700")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        
        # Performance optimization
        self.current_data = []
        self.update_queue = queue.Queue()
        self.running = True
        self.last_search_time = 0
        
        # Selenium settings
        self.use_selenium = True
        self.headless_mode = False
        
        self.create_widgets()
        self.check_queue()

    def on_close(self):
        """Handle window close gracefully"""
        self.running = False
        if self.scraper:
            self.scraper.close()
        self.root.destroy()

    def check_queue(self):
        """Process GUI update queue"""
        while not self.update_queue.empty():
            try:
                task = self.update_queue.get_nowait()
                task()
            except queue.Empty:
                break
                
        if self.running:
            self.root.after(100, self.check_queue)

    def create_widgets(self):
        """Create all GUI components"""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.create_search_tab()
        self.create_ml_tab()
        self.create_analytics_tab()

    def create_search_tab(self):
        """Create search tab with optimized layout"""
        self.search_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.search_frame, text="Search & Browse")
        
        # Search controls
        top = ttk.Frame(self.search_frame, padding=10)
        top.pack(fill=tk.X)
        
        ttk.Label(top, text="Search:").pack(side=tk.LEFT)
        self.entry = ttk.Entry(top, width=40)
        self.entry.pack(side=tk.LEFT, padx=5)
        self.entry.bind('<Return>', lambda e: self.search())
        
        ttk.Button(top, text="Search", command=self.search).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(top, text="Pages:").pack(side=tk.LEFT, padx=(20,5))
        self.pages_var = tk.StringVar(value="3")
        pages_spinner = ttk.Spinbox(top, from_=1, to=10, width=5, textvariable=self.pages_var)
        pages_spinner.pack(side=tk.LEFT)
        
        # Browser mode controls
        browser_frame = ttk.Frame(self.search_frame, padding=5)
        browser_frame.pack(fill=tk.X)
        
        ttk.Label(browser_frame, text="Browser Mode:").pack(side=tk.LEFT)
        
        self.selenium_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(browser_frame, text="Use Selenium (Visible Browser)", 
                       variable=self.selenium_var, command=self.on_mode_change).pack(side=tk.LEFT, padx=5)
        
        self.headless_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(browser_frame, text="Headless Mode", 
                       variable=self.headless_var).pack(side=tk.LEFT, padx=5)
        
        # Status indicator
        self.browser_status = ttk.Label(browser_frame, text="🌐 Selenium Ready", foreground="green")
        self.browser_status.pack(side=tk.LEFT, padx=10)
        
        # Sorting controls
        sort_frame = ttk.Frame(self.search_frame, padding=5)
        sort_frame.pack(fill=tk.X)
        
        ttk.Label(sort_frame, text="Sort by:").pack(side=tk.LEFT)
        self.sort_var = tk.StringVar()
        sort_combo = ttk.Combobox(sort_frame, textvariable=self.sort_var, 
                                 values=["Title", "Price", "Shipping", "Condition"], 
                                 state="readonly", width=15)
        sort_combo.pack(side=tk.LEFT, padx=5)
        sort_combo.bind('<<ComboboxSelected>>', self.on_sort_change)
        
        self.reverse_var = tk.BooleanVar()
        ttk.Checkbutton(sort_frame, text="Reverse", variable=self.reverse_var, 
                       command=self.on_sort_change).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(sort_frame, text="Train ML Model", command=self.train_model).pack(side=tk.RIGHT, padx=5)
        
        self.status = ttk.Label(self.search_frame, text="Ready to search...")
        self.status.pack(pady=5)

        # Results table
        columns = ("Title", "Price", "Shipping", "Condition")
        frame = ttk.Frame(self.search_frame)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.tree = ttk.Treeview(frame, columns=columns, show="headings")
        for col in columns:
            self.tree.heading(col, text=col, command=lambda c=col: self.table.sort_by_column(c))
            self.tree.column(col, width=400 if col == "Title" else 120)

        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.table = Table(self.tree)

    def create_ml_tab(self):
        """Create ML prediction tab"""
        self.ml_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.ml_frame, text="ML Price Prediction")
        
        pred_frame = ttk.LabelFrame(self.ml_frame, text="Price Prediction", padding=10)
        pred_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(pred_frame, text="Product Title:").grid(row=0, column=0, sticky="w", padx=5, pady=2)
        self.pred_title_entry = ttk.Entry(pred_frame, width=50)
        self.pred_title_entry.grid(row=0, column=1, columnspan=2, padx=5, pady=2)
        
        ttk.Label(pred_frame, text="Condition:").grid(row=1, column=0, sticky="w", padx=5, pady=2)
        self.pred_condition_var = tk.StringVar(value="Good")
        condition_combo = ttk.Combobox(pred_frame, textvariable=self.pred_condition_var,
                                     values=["New", "Like New", "Excellent", "Very Good", "Good", "Acceptable", "Poor"],
                                     state="readonly")
        condition_combo.grid(row=1, column=1, padx=5, pady=2, sticky="w")
        
        ttk.Label(pred_frame, text="Shipping:").grid(row=1, column=2, sticky="w", padx=5, pady=2)
        self.pred_shipping_entry = ttk.Entry(pred_frame, width=15)
        self.pred_shipping_entry.insert(0, "Free")
        self.pred_shipping_entry.grid(row=1, column=3, padx=5, pady=2)
        
        ttk.Button(pred_frame, text="Predict Price", command=self.predict_price).grid(row=2, column=0, pady=10)
        ttk.Button(pred_frame, text="Find Similar Products", command=self.find_similar).grid(row=2, column=1, pady=10)
        
        results_frame = ttk.LabelFrame(self.ml_frame, text="Prediction Results", padding=10)
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.ml_results = tk.Text(results_frame, height=20, wrap=tk.WORD)
        ml_scrollbar = ttk.Scrollbar(results_frame, orient="vertical", command=self.ml_results.yview)
        self.ml_results.configure(yscrollcommand=ml_scrollbar.set)
        self.ml_results.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ml_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def create_analytics_tab(self):
        """Create analytics tab"""
        self.analytics_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.analytics_frame, text="Analytics")
        
        perf_frame = ttk.LabelFrame(self.analytics_frame, text="Model Performance", padding=10)
        perf_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.performance_text = tk.Text(perf_frame, height=6, wrap=tk.WORD)
        self.performance_text.pack(fill=tk.X)
        
        chart_frame = ttk.LabelFrame(self.analytics_frame, text="Price Distribution", padding=10)
        chart_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.fig, self.ax = plt.subplots(1, 1, figsize=(10, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, chart_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def on_mode_change(self):
        """Handle browser mode change"""
        self.use_selenium = self.selenium_var.get()
        self.headless_mode = self.headless_var.get()
        
        # Close existing scraper if any
        if self.scraper:
            self.scraper.close()
            self.scraper = None
        
        # Update status
        if self.use_selenium:
            self.browser_status.config(text="🌐 Selenium Ready", foreground="green")
        else:
            self.browser_status.config(text="📡 Requests Mode", foreground="blue")

    def search(self):
        """Handle search with rate limiting"""
        current_time = time.time()
        if current_time - self.last_search_time < 5:  # 5 second cooldown
            messagebox.showwarning("Warning", "Please wait a few seconds between searches")
            return
        self.last_search_time = current_time
        
        query = self.entry.get().strip()
        if not query:
            self.update_queue.put(lambda: messagebox.showwarning("Warning", "Please enter a search term."))
            return
        
        pages = min(int(self.pages_var.get()), 5)  # Limit to 5 pages max
        self.update_queue.put(lambda: self.status.config(text=f"Initializing scraper..."))
        
        # Initialize scraper with current settings
        if not self.scraper:
            self.scraper = Scraper(
                use_selenium=self.selenium_var.get(),
                headless=self.headless_var.get()
            )
        
        self.update_queue.put(lambda: self.status.config(text=f"Searching {pages} pages..."))
        
        # Use thread for search
        threading.Thread(target=self.do_search, args=(query, pages), daemon=True).start()
    
    def do_search(self, query, pages):
        """Perform search in background"""
        try:
            # Update status for Selenium mode
            if self.scraper.use_selenium:
                self.update_queue.put(lambda: self.status.config(text="🌐 Opening browser and navigating to eBay..."))
            
            data = self.scraper.scrape(query, pages=pages)
            
            if not data:
                self.update_queue.put(lambda: self.status.config(text="No results found"))
                return

            self.current_data = data
            self.update_queue.put(lambda: self.update_search_results(data, query))

        except Exception as e:
            self.update_queue.put(lambda: messagebox.showerror("Error", f"Search failed: {str(e)}"))
            self.update_queue.put(lambda: self.status.config(text="Search failed"))

    def update_search_results(self, data, query):
        """Update UI with search results"""
        if not self.tree.winfo_exists():
            return
            
        self.table.update(data)
        
        # Save to CSV in background
        threading.Thread(target=self.save_to_csv, args=(data, query), daemon=True).start()
        
        valid_prices = len([item for item in data if item['NumericPrice'] > 0])
        self.status.config(text=f"Found {len(data)} items ({valid_prices} with valid prices)")
        
        self.update_analytics()

    def save_to_csv(self, data, query):
        """Save data to CSV in background"""
        try:
            df = pd.DataFrame(data)
            filename = f"ebay_{query.replace(' ', '_')}_{int(time.time())}.csv"
            df.to_csv(filename, index=False)
            self.update_queue.put(lambda: self.status.config(
                text=f"{self.status.cget('text')} | Saved to {filename}"))
        except Exception as e:
            print(f"Error saving CSV: {e}")

    def on_sort_change(self, event=None):
        """Handle sort column change"""
        if self.sort_var.get() and self.current_data:
            column = self.sort_var.get()
            self.table.sort_column = column
            self.table.sort_reverse = self.reverse_var.get()
            self.table.sort_by_column(column)

    def train_model(self):
        """Train ML model with progress feedback"""
        if not self.current_data:
            messagebox.showwarning("Warning", "No data available. Please search for products first.")
            return
        
        self.status.config(text="Training ML model...")
        
        def do_train():
            try:
                start_time = time.time()
                performance = self.predictor.train(self.current_data)
                train_time = time.time() - start_time
                
                perf_text = f"Model Training Results (took {train_time:.1f}s):\n"
                if performance.get("status") == "skipped":
                    perf_text += performance["message"] + "\n"
                else:
                    perf_text += f"Training samples: {performance['train_size']}\n"
                    perf_text += f"Test samples: {performance['test_size']}\n"
                    if performance['test_size'] > 0:
                        perf_text += f"Mean Absolute Error: ${performance['MAE']:.2f}\n"
                        perf_text += f"R² Score: {performance['R2']:.3f}\n"
                perf_text += f"\nModel is ready for predictions!"
                
                self.update_queue.put(lambda: self.performance_text.delete(1.0, tk.END))
                self.update_queue.put(lambda: self.performance_text.insert(tk.END, perf_text))
                self.update_queue.put(lambda: self.status.config(text="ML model trained successfully!"))
                
            except Exception as e:
                self.update_queue.put(lambda: messagebox.showerror("Error", f"Failed to train model: {str(e)}"))
                self.update_queue.put(lambda: self.status.config(text="Model training failed"))
        
        threading.Thread(target=do_train, daemon=True).start()

    def predict_price(self):
        """Predict price with progress feedback"""
        if not self.predictor.is_trained:
            messagebox.showwarning("Warning", "Please train the ML model first.")
            return
        
        title = self.pred_title_entry.get().strip()
        if not title:
            messagebox.showwarning("Warning", "Please enter a product title.")
            return
        
        self.ml_results.delete(1.0, tk.END)
        self.ml_results.insert(tk.END, "Calculating prediction...")
        
        def do_prediction():
            try:
                condition = self.pred_condition_var.get()
                shipping = self.pred_shipping_entry.get()
                
                start_time = time.time()
                predicted_price = self.predictor.predict_price(title, condition, shipping)
                pred_time = time.time() - start_time
                
                result_text = f"=== PRICE PREDICTION (took {pred_time:.2f}s) ===\n\n"
                result_text += f"Product: {title}\n"
                result_text += f"Condition: {condition}\n"
                result_text += f"Shipping: {shipping}\n"
                result_text += f"Predicted Price: ${predicted_price:.2f}\n\n"
                
                if self.current_data:
                    prices = [item['NumericPrice'] for item in self.current_data if item['NumericPrice'] > 0]
                    if prices:
                        min_price = min(prices)
                        max_price = max(prices)
                        avg_price = np.mean(prices)
                        
                        result_text += f"Market Analysis (from current search):\n"
                        result_text += f"Price Range: ${min_price:.2f} - ${max_price:.2f}\n"
                        result_text += f"Average Price: ${avg_price:.2f}\n"
                        
                        if predicted_price < avg_price * 0.8:
                            result_text += f"💰 This price is BELOW average - Good deal!\n"
                        elif predicted_price > avg_price * 1.2:
                            result_text += f"💸 This price is ABOVE average - Premium item\n"
                        else:
                            result_text += f"📊 This price is around market average\n"
                
                self.update_queue.put(lambda: self.ml_results.delete(1.0, tk.END))
                self.update_queue.put(lambda: self.ml_results.insert(tk.END, result_text))
                
            except Exception as e:
                self.update_queue.put(lambda: messagebox.showerror("Error", f"Prediction failed: {str(e)}"))
        
        threading.Thread(target=do_prediction, daemon=True).start()

    def find_similar(self):
        """Find similar products with progress feedback"""
        title = self.pred_title_entry.get().strip()
        if not title:
            messagebox.showwarning("Warning", "Please enter a product title.")
            return
        
        if not self.current_data:
            messagebox.showwarning("Warning", "No data available. Please search for products first.")
            return
        
        self.ml_results.delete(1.0, tk.END)
        self.ml_results.insert(tk.END, "Searching for similar products...")
        
        def do_similar_search():
            try:
                start_time = time.time()
                similar_products = self.predictor.find_similar_products(title, self.current_data)
                search_time = time.time() - start_time
                
                result_text = f"=== SIMILAR PRODUCTS (took {search_time:.2f}s) ===\n\n"
                result_text += f"Searching for products similar to: {title}\n\n"
                
                if similar_products:
                    for i, item in enumerate(similar_products, 1):
                        product = item['product']
                        similarity = item['similarity']
                        
                        result_text += f"{i}. Similarity: {similarity:.2%}\n"
                        result_text += f"   Title: {product['Title'][:80]}...\n"
                        result_text += f"   Price: ${product['NumericPrice']:.2f}\n"
                        result_text += f"   Condition: {product['Condition']}\n"
                        result_text += f"   Shipping: {product['Shipping']}\n\n"
                else:
                    result_text += "No similar products found in current data.\n"
                    result_text += "Try searching for more related products first.\n"
                
                self.update_queue.put(lambda: self.ml_results.delete(1.0, tk.END))
                self.update_queue.put(lambda: self.ml_results.insert(tk.END, result_text))
                
            except Exception as e:
                self.update_queue.put(lambda: messagebox.showerror("Error", f"Similar product search failed: {str(e)}"))
        
        threading.Thread(target=do_similar_search, daemon=True).start()

    def update_analytics(self):
        """Update analytics tab with current data"""
        if not self.current_data or not self.canvas.get_tk_widget().winfo_exists():
            return
        
        prices = [item['NumericPrice'] for item in self.current_data if item['NumericPrice'] > 0]
        
        if prices:
            self.ax.clear()
            self.ax.hist(prices, bins=min(20, len(prices)), alpha=0.7, color='skyblue', edgecolor='black')
            self.ax.set_xlabel('Price ($)')
            self.ax.set_ylabel('Frequency')
            self.ax.set_title('Price Distribution')
            self.ax.grid(True, alpha=0.3)
            
            mean_price = np.mean(prices)
            median_price = np.median(prices)
            self.ax.axvline(mean_price, color='red', linestyle='--', label=f'Mean: ${mean_price:.2f}')
            self.ax.axvline(median_price, color='green', linestyle='--', label=f'Median: ${median_price:.2f}')
            self.ax.legend()
            
            self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()