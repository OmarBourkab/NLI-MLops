import os
import pandas as pd
import numpy as np

def generate_health_data():
    """Generates synthetic training and testing data for the Health domain."""
    premises = [
        "A clinical trial involving 500 patients showed that drug X reduces blood pressure by 10% on average.",
        "Recent studies indicate that consuming high amounts of sugar daily increases the risk of type 2 diabetes.",
        "Regular physical exercise for 30 minutes a day strengthens the cardiovascular system and improves mental health.",
        "Scientific consensus shows that vaccines are highly effective at preventing infectious diseases and saving lives.",
        "A diet rich in green leafy vegetables and low in processed foods reduces the risk of heart disease.",
        "Getting 7 to 9 hours of sleep per night is essential for cognitive function and immune system health.",
        "Chronic stress triggers the release of cortisol, which can lead to weight gain and high blood pressure.",
        "Drinking at least 2 liters of water daily helps maintain kidney function and body hydration.",
        "Smoking tobacco products causes severe damage to the lungs and significantly increases cancer risk.",
        "Vitamin D supplementation improves bone density and supports overall immune system regulation."
    ]
    
    # Hypotheses templates for [Entailment, Contradiction, Neutral]
    templates = [
        # Entailment
        [
            "Drug X can lower blood pressure.",
            "Sugar consumption is linked to a higher risk of type 2 diabetes.",
            "Exercise has positive effects on heart health and mental well-being.",
            "Vaccines protect against infectious illnesses.",
            "Eating green leafy vegetables lowers the chance of cardiovascular disease.",
            "Adequate sleep supports brain function and immune defense.",
            "Stress hormones can raise blood pressure and contribute to weight gain.",
            "Hydration is key for proper kidney operation.",
            "Smoking is harmful to lungs and elevates cancer risk.",
            "Vitamin D supports bone strength and immunity."
        ],
        # Contradiction
        [
            "Drug X increases blood pressure.",
            "Eating sugar prevents type 2 diabetes.",
            "Daily physical exercise weakens the heart.",
            "Vaccines are completely ineffective and do not save lives.",
            "Leafy greens increase the likelihood of developing heart problems.",
            "Sleep deprivation is beneficial for cognitive performance.",
            "High stress levels decrease cortisol and prevent weight gain.",
            "Dehydration promotes optimal kidney performance.",
            "Tobacco usage improves lung capacity and lowers cancer risk.",
            "Vitamin D weakens bones and impairs immune regulation."
        ],
        # Neutral
        [
            "Drug X is the most popular blood pressure medication in the world.",
            "Sugar is the primary cause of tooth decay in children.",
            "Exercise is best done in the early morning hours.",
            "Some vaccines require multiple booster doses for long-term efficacy.",
            "Vegetable diets are more expensive than fast food diets.",
            "Most adults sleep less than 6 hours per night due to screen time.",
            "Yoga is the most effective way to manage chronic stress.",
            "Tap water is safer to drink than bottled spring water.",
            "Vaping is becoming more popular than traditional cigarette smoking.",
            "Sunlight exposure is the best natural source of Vitamin D."
        ]
    ]
    
    data = []
    # Expand dataset by adding slight variations
    variations = [
        ("", ""),
        ("According to medical records, ", " that was reported recently"),
        ("It is confirmed that ", " based on observations"),
        ("Doctors agree that ", ""),
        ("Clinical data shows ", " in the test groups"),
    ]
    
    for i in range(len(premises)):
        premise = premises[i]
        for label_idx in range(3):
            hypothesis = templates[label_idx][i]
            for prefix, suffix in variations:
                mod_premise = f"{prefix}{premise}{suffix}"
                # Add slight noise to hypothesis
                mod_hypothesis = f"{hypothesis}"
                data.append({
                    "premise": mod_premise,
                    "hypothesis": mod_hypothesis,
                    "label": label_idx,
                    "domain": "health"
                })
                
    return pd.DataFrame(data)

def generate_crypto_data():
    """Generates synthetic drift data for the Cryptocurrency domain."""
    premises = [
        "Bitcoin price fell by 15% after the central bank announced strict regulations on digital asset transactions.",
        "A new smart contract vulnerability in Protocol Y led to a loss of $10 million in user funds.",
        "Staking rewards for Ethereum have increased to 5% APR due to high transaction volume on the network.",
        "The SEC approved several spot Ethereum exchange-traded funds, boosting institutional investor demand.",
        "Layer 2 scaling solutions have reduced gas fees on the network by over 90% this quarter.",
        "A major mining pool shut down its operations in region Z due to soaring electricity costs.",
        "Non-fungible token sales reached a record high, driven by digital art auctions in New York.",
        "A decentralized autonomous organization voted to allocate 40% of its treasury to liquidity pools.",
        "A popular stablecoin lost its dollar peg briefly due to a sudden wave of panic selling.",
        "The upcoming Bitcoin halving event will reduce block rewards from 3.125 to 1.5625 BTC."
    ]
    
    # Hypotheses templates for [Entailment, Contradiction, Neutral]
    templates = [
        # Entailment
        [
            "Government regulations led to a drop in Bitcoin's value.",
            "Security issues in Protocol Y resulted in a financial loss.",
            "Users can earn higher returns by staking Ethereum now.",
            "Institutional demand increased after the SEC approved Ethereum ETFs.",
            "Gas fees are lower thanks to Layer 2 protocols.",
            "High power expenses caused a mining pool to close in region Z.",
            "NFT sales volumes peaked due to digital art demand.",
            "The DAO decided to commit treasury funds to liquidity pools.",
            "The stablecoin experienced de-pegging amid market panic.",
            "Bitcoin block rewards will be cut in half."
        ],
        # Contradiction
        [
            "Bitcoin's price increased after regulatory announcements.",
            "Protocol Y is completely secure and lost no funds.",
            "Staking Ethereum currently yields zero interest.",
            "SEC rejection of ETFs reduced Ethereum demand.",
            "Layer 2 scaling has increased transaction fees.",
            "Mining pool Z expanded operations because electricity became cheaper.",
            "Digital art sales hit an all-time low this month.",
            "The DAO rejected allocating treasury to liquidity pools.",
            "The stablecoin maintained its exact dollar peg perfectly.",
            "Bitcoin block rewards will double during the halving."
        ],
        # Neutral
        [
            "Ethereum price also fell following the regulatory news.",
            "The hackers behind the Protocol Y vulnerability are located in Europe.",
            "Solana staking rewards are higher than Ethereum's.",
            "Bitcoin ETFs were approved earlier in the year.",
            "Arbitrum is the most widely used Layer 2 solution.",
            "Region Z is planning to transition entirely to renewable energy.",
            "OpenSea remains the dominant marketplace for NFT transactions.",
            "Staking pool voting requires holding governance tokens.",
            "Tether is the largest stablecoin by market capitalization.",
            "Miners are upgrading to more efficient ASIC hardware."
        ]
    ]
    
    data = []
    variations = [
        ("", ""),
        ("Market reports show that ", " yesterday afternoon"),
        ("It was observed that ", " according to exchange data"),
        ("Analysts report that ", ""),
        ("On-chain data indicates ", " in the latest epoch"),
    ]
    
    for i in range(len(premises)):
        premise = premises[i]
        for label_idx in range(3):
            hypothesis = templates[label_idx][i]
            for prefix, suffix in variations:
                mod_premise = f"{prefix}{premise}{suffix}"
                mod_hypothesis = f"{hypothesis}"
                data.append({
                    "premise": mod_premise,
                    "hypothesis": mod_hypothesis,
                    "label": label_idx,
                    "domain": "crypto"
                })
                
    return pd.DataFrame(data)

def main():
    os.makedirs("data", exist_ok=True)
    
    print("Generating Health NLI data...")
    health_df = generate_health_data()
    # Shuffle
    health_df = health_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Split health into train and test
    split_idx = int(len(health_df) * 0.8)
    train_df = health_df.iloc[:split_idx]
    test_df = health_df.iloc[split_idx:]
    
    print("Generating Crypto NLI data (drift dataset)...")
    crypto_df = generate_crypto_data()
    crypto_df = crypto_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save datasets
    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)
    crypto_df.to_csv("data/drift.csv", index=False)
    
    print(f"Dataset generation complete!")
    print(f"Train samples (Health): {len(train_df)}")
    print(f"Test samples (Health): {len(test_df)}")
    print(f"Drift samples (Crypto): {len(crypto_df)}")

if __name__ == "__main__":
    main()
