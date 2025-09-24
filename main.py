from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import json
import os
from pathlib import Path
from pydantic import BaseModel
from typing import List, Dict, Any
import uvicorn
import re
import random
import base64
from PIL import Image
import io
import numpy as np
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(
    title="AI Agriculture Soil Analysis API (Simple Version)",
    description="API for soil type classification, crop recommendation, and pesticide suggestion - No ML model required",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load datasets
df = pd.read_csv("data/sample_soil_dataset.csv")

# Load pest dataset with proper parsing
def load_pest_dataset():
    pest_data = []
    with open("data/sample_pest_dataset.csv", 'r') as f:
        lines = f.readlines()
    
    # Skip header
    for line in lines[1:]:
        # Split by comma and clean up spaces
        parts = [part.strip() for part in line.strip().split(',')]
        if len(parts) >= 4:
            image_path = parts[0]
            pest_name = parts[1]
            # The affected_crops and recommended_pesticides are in the remaining parts
            # Find where the crops end and pesticides begin
            crops_parts = []
            pesticides_parts = []
            
            # Look for the pattern: crops end with a pesticide name
            pesticide_keywords = ['Imidacloprid', 'Carbaryl', 'Dimethoate', 'Mancozeb', 'Bt-Kurstaki', 'Chlorpyrifos', 'Thiamethoxam', 'Abamectin', 'Hexythiazox', 'Indoxacarb', 'Spinosad', 'Cartap', 'Phostoxin', 'Malathion']
            
            in_pesticides = False
            for part in parts[2:]:
                if part in pesticide_keywords or in_pesticides:
                    in_pesticides = True
                    pesticides_parts.append(part)
                else:
                    crops_parts.append(part)
            
            affected_crops = ', '.join(crops_parts) if crops_parts else ""
            recommended_pesticides = ', '.join(pesticides_parts) if pesticides_parts else ""
            
            pest_data.append({
                'image_path': image_path,
                'pest_name': pest_name,
                'affected_crops': affected_crops,
                'recommended_pesticides': recommended_pesticides
            })
    
    return pd.DataFrame(pest_data)

def translate_crop_names(crops, language="en"):
    """Translate crop names to the specified language"""
    crop_translations = {
        'en': {
            'Rice': 'Rice', 'Wheat': 'Wheat', 'Maize': 'Maize', 'Cotton': 'Cotton',
            'Sugarcane': 'Sugarcane', 'Tomato': 'Tomato', 'Potato': 'Potato',
            'Onion': 'Onion', 'Chilli': 'Chilli', 'Brinjal': 'Brinjal',
            'Okra': 'Okra', 'Cabbage': 'Cabbage', 'Cauliflower': 'Cauliflower',
            'Paddy': 'Paddy', 'Jute': 'Jute', 'Soybean': 'Soybean',
            'Groundnut': 'Groundnut', 'Sunflower': 'Sunflower', 'Mustard': 'Mustard'
        },
        'hi': {
            'Rice': 'चावल', 'Wheat': 'गेहूं', 'Maize': 'मक्का', 'Cotton': 'कपास',
            'Sugarcane': 'गन्ना', 'Tomato': 'टमाटर', 'Potato': 'आलू',
            'Onion': 'प्याज', 'Chilli': 'मिर्च', 'Brinjal': 'बैंगन',
            'Okra': 'भिंडी', 'Cabbage': 'पत्ता गोभी', 'Cauliflower': 'फूल गोभी',
            'Paddy': 'धान', 'Jute': 'जूट', 'Soybean': 'सोयाबीन',
            'Groundnut': 'मूंगफली', 'Sunflower': 'सूरजमुखी', 'Mustard': 'सरसों'
        },
        'te': {
            'Rice': 'వరి', 'Wheat': 'గోధుమలు', 'Maize': 'మొక్కజొన్న', 'Cotton': 'పత్తి',
            'Sugarcane': 'చెరకు', 'Tomato': 'టమాట', 'Potato': 'బంగాళాదుంప',
            'Onion': 'ఉల్లి', 'Chilli': 'మిరపకాయ', 'Brinjal': 'వంకాయ',
            'Okra': 'బెండకాయ', 'Cabbage': 'కోసుకూర', 'Cauliflower': 'కాలిఫ్లవర్',
            'Paddy': 'వరి', 'Jute': 'జనపనార', 'Soybean': 'సోయాబీన్',
            'Groundnut': 'వేరుశెనగ', 'Sunflower': 'పొద్దుతిరుగుడు', 'Mustard': 'ఆవాలు'
        }
    }
    
    translated_crops = []
    for crop in crops:
        translated_crop = crop_translations.get(language, crop_translations['en']).get(crop, crop)
        translated_crops.append(translated_crop)
    return translated_crops

def translate_pesticide_names(pesticides, language="en"):
    """Translate pesticide names to the specified language"""
    pesticide_translations = {
        'en': {
            'Imidacloprid': 'Imidacloprid', 'Carbaryl': 'Carbaryl', 'Dimethoate': 'Dimethoate',
            'Mancozeb': 'Mancozeb', 'Bt-Kurstaki': 'Bt-Kurstaki', 'Chlorpyrifos': 'Chlorpyrifos',
            'Thiamethoxam': 'Thiamethoxam', 'Abamectin': 'Abamectin', 'Hexythiazox': 'Hexythiazox',
            'Indoxacarb': 'Indoxacarb', 'Spinosad': 'Spinosad', 'Cartap': 'Cartap',
            'Phostoxin': 'Phostoxin', 'Malathion': 'Malathion', 'Acephate': 'Acephate',
            'Copper Oxychloride': 'Copper Oxychloride', 'Carbendazim': 'Carbendazim',
            'Monocrotophos': 'Monocrotophos'
        },
        'hi': {
            'Imidacloprid': 'इमिडाक्लोप्रिड', 'Carbaryl': 'कार्बरिल', 'Dimethoate': 'डाइमेथोएट',
            'Mancozeb': 'मैंकोज़ेब', 'Bt-Kurstaki': 'बीटी-कुरस्टाकी', 'Chlorpyrifos': 'क्लोरपाइरीफॉस',
            'Thiamethoxam': 'थायामेथोक्साम', 'Abamectin': 'अबामेक्टिन', 'Hexythiazox': 'हेक्सीथियाज़ॉक्स',
            'Indoxacarb': 'इंडोक्साकार्ब', 'Spinosad': 'स्पिनोसैड', 'Cartap': 'कार्टैप',
            'Phostoxin': 'फॉस्टॉक्सिन', 'Malathion': 'मैलाथियॉन', 'Acephate': 'एसिफेट',
            'Copper Oxychloride': 'कॉपर ऑक्सीक्लोराइड', 'Carbendazim': 'कार्बेंडाज़िम',
            'Monocrotophos': 'मोनोक्रोटोफॉस'
        },
        'te': {
            'Imidacloprid': 'ఇమిడాక్లోప్రిడ్', 'Carbaryl': 'కార్బరిల్', 'Dimethoate': 'డైమెథోయేట్',
            'Mancozeb': 'మాన్కోజెబ్', 'Bt-Kurstaki': 'బీటీ-కుర్స్తాకి', 'Chlorpyrifos': 'క్లోర్పైరిఫోస్',
            'Thiamethoxam': 'థైయమెథోక్సామ్', 'Abamectin': 'అబామెక్టిన్', 'Hexythiazox': 'హెక్సీథియాజోక్స్',
            'Indoxacarb': 'ఇండోక్సాకార్బ్', 'Spinosad': 'స్పినోసాడ్', 'Cartap': 'కార్టాప్',
            'Phostoxin': 'ఫోస్టోక్సిన్', 'Malathion': 'మాలాథియాన్', 'Acephate': 'ఎసిఫేట్',
            'Copper Oxychloride': 'కాపర్ ఆక్సీక్లోరైడ్', 'Carbendazim': 'కార్బెండాజిమ్',
            'Monocrotophos': 'మోనోక్రోటోఫోస్'
        }
    }
    
    translated_pesticides = []
    for pesticide in pesticides:
        translated_pesticide = pesticide_translations.get(language, pesticide_translations['en']).get(pesticide, pesticide)
        translated_pesticides.append(translated_pesticide)
    return translated_pesticides

def translate_soil_type(soil_type, language="en"):
    """Translate soil type to the specified language"""
    soil_translations = {
        'en': {
            'red': 'Red Soil', 'black': 'Black Soil', 'sandy': 'Sandy Soil',
            'clayey': 'Clayey Soil', 'loamy': 'Loamy Soil', 'peaty': 'Peaty Soil',
            'saline': 'Saline Soil'
        },
        'hi': {
            'red': 'लाल मिट्टी', 'black': 'काली मिट्टी', 'sandy': 'रेतीली मिट्टी',
            'clayey': 'चिकनी मिट्टी', 'loamy': 'दोमट मिट्टी', 'peaty': 'पीट मिट्टी',
            'saline': 'नमकीन मिट्टी'
        },
        'te': {
            'red': 'ఎరుపు నేల', 'black': 'నలుపు నేల', 'sandy': 'ఇసుక నేల',
            'clayey': 'మట్టి నేల', 'loamy': 'దోమట్ నేల', 'peaty': 'పీట్ నేల',
            'saline': 'ఉప్పు నేల'
        }
    }
    
    return soil_translations.get(language, soil_translations['en']).get(soil_type, soil_type)

def translate_pest_name(pest_name, language="en"):
    """Translate pest name to the specified language"""
    pest_translations = {
        'en': {
            'Aphid': 'Aphid', 'Leafhopper': 'Leafhopper', 'Caterpillar': 'Caterpillar',
            'Whitefly': 'Whitefly', 'Mite': 'Mite', 'Bollworm': 'Bollworm',
            'Stem Borer': 'Stem Borer', 'Jassid': 'Jassid', 'Red Spider Mite': 'Red Spider Mite',
            'Rice Weevil': 'Rice Weevil'
        },
        'hi': {
            'Aphid': 'माहू', 'Leafhopper': 'पत्ती कूदने वाला', 'Caterpillar': 'कैटरपिलर',
            'Whitefly': 'सफेद मक्खी', 'Mite': 'कीट', 'Bollworm': 'बोलवर्म',
            'Stem Borer': 'तना छेदक', 'Jassid': 'जैसिड', 'Red Spider Mite': 'लाल मकड़ी',
            'Rice Weevil': 'चावल का भृंग'
        },
        'te': {
            'Aphid': 'ఆఫిడ్', 'Leafhopper': 'ఆకు దూకేది', 'Caterpillar': 'క్యాటర్పిలర్',
            'Whitefly': 'తెల్ల ఈగ', 'Mite': 'కీటకం', 'Bollworm': 'బోల్వర్మ్',
            'Stem Borer': 'కాండం తొలుచుక', 'Jassid': 'జాసిడ్', 'Red Spider Mite': 'ఎరుపు సాలెపురుగు',
            'Rice Weevil': 'వరి బీటిల్'
        }
    }
    
    return pest_translations.get(language, pest_translations['en']).get(pest_name, pest_name)

def translate_analysis_text(text, language="en"):
    """Translate common analysis text to the specified language"""
    text_translations = {
        'en': {
            'Soil Analysis Results': 'Soil Analysis Results',
            'Recommended Crops': 'Recommended Crops',
            'Recommended Pesticides': 'Recommended Pesticides',
            'Soil Properties': 'Soil Properties',
            'pH Level': 'pH Level',
            'Moisture Content': 'Moisture Content',
            'Organic Matter': 'Organic Matter',
            'Pest Analysis Results': 'Pest Analysis Results',
            'Disease Information': 'Disease Information',
            'Damage Symptoms': 'Damage Symptoms',
            'Recommended Treatments': 'Recommended Treatments',
            'Prevention Measures': 'Prevention Measures'
        },
        'hi': {
            'Soil Analysis Results': 'मिट्टी विश्लेषण परिणाम',
            'Recommended Crops': 'अनुशंसित फसलें',
            'Recommended Pesticides': 'अनुशंसित कीटनाशक',
            'Soil Properties': 'मिट्टी के गुण',
            'pH Level': 'pH स्तर',
            'Moisture Content': 'नमी की मात्रा',
            'Organic Matter': 'कार्बनिक पदार्थ',
            'Pest Analysis Results': 'कीट विश्लेषण परिणाम',
            'Disease Information': 'रोग की जानकारी',
            'Damage Symptoms': 'क्षति के लक्षण',
            'Recommended Treatments': 'अनुशंसित उपचार',
            'Prevention Measures': 'रोकथाम के उपाय'
        },
        'te': {
            'Soil Analysis Results': 'నేల విశ్లేషణ ఫలితాలు',
            'Recommended Crops': 'సిఫారసు చేసిన పంటలు',
            'Recommended Pesticides': 'సిఫారసు చేసిన కీటకనాశకాలు',
            'Soil Properties': 'నేల లక్షణాలు',
            'pH Level': 'pH స్థాయి',
            'Moisture Content': 'తేమ కంటెంట్',
            'Organic Matter': 'సేంద్రీయ పదార్థం',
            'Pest Analysis Results': 'కీటక విశ్లేషణ ఫలితాలు',
            'Disease Information': 'వ్యాధి సమాచారం',
            'Damage Symptoms': 'నష్టపరిచే లక్షణాలు',
            'Recommended Treatments': 'సిఫారసు చేసిన చికిత్సలు',
            'Prevention Measures': 'నివారణ చర్యలు'
        }
    }
    
    return text_translations.get(language, text_translations['en']).get(text, text)

def generate_soil_properties(soil_type: str, ph_level: str, moisture_level: str) -> Dict[str, float]:
    """Generate realistic soil properties based on soil type and characteristics"""
    
    # Base properties for different soil types
    soil_base_properties = {
        'red': {
            'pH': 6.0, 'nitrogen': 45.0, 'phosphorus': 30.0, 'potassium': 35.0, 'moisture': 25.0
        },
        'black': {
            'pH': 7.2, 'nitrogen': 65.0, 'phosphorus': 45.0, 'potassium': 55.0, 'moisture': 35.0
        },
        'sandy': {
            'pH': 6.5, 'nitrogen': 25.0, 'phosphorus': 20.0, 'potassium': 30.0, 'moisture': 15.0
        },
        'clayey': {
            'pH': 7.0, 'nitrogen': 50.0, 'phosphorus': 40.0, 'potassium': 45.0, 'moisture': 40.0
        },
        'loamy': {
            'pH': 6.8, 'nitrogen': 55.0, 'phosphorus': 35.0, 'potassium': 50.0, 'moisture': 30.0
        },
        'peaty': {
            'pH': 5.5, 'nitrogen': 70.0, 'phosphorus': 25.0, 'potassium': 40.0, 'moisture': 50.0
        },
        'saline': {
            'pH': 8.0, 'nitrogen': 20.0, 'phosphorus': 15.0, 'potassium': 25.0, 'moisture': 20.0
        }
    }
    
    # Get base properties for the soil type
    base_props = soil_base_properties.get(soil_type.lower(), soil_base_properties['loamy'])
    
    # Adjust pH based on detected pH level
    ph_adjustments = {
        'acidic': -0.8,
        'neutral': 0.0,
        'alkaline': +0.8
    }
    base_props['pH'] += ph_adjustments.get(ph_level, 0.0)
    
    # Adjust moisture based on detected moisture level
    moisture_adjustments = {
        'dry': -10.0,
        'normal': 0.0,
        'wet': +15.0
    }
    base_props['moisture'] += moisture_adjustments.get(moisture_level, 0.0)
    
    # Add some realistic variation (±10%)
    import random
    for key in base_props:
        if key != 'pH':  # pH has different range
            variation = random.uniform(-0.1, 0.1)
            base_props[key] = max(0, base_props[key] * (1 + variation))
        else:
            variation = random.uniform(-0.2, 0.2)
            base_props[key] = max(4.0, min(9.0, base_props[key] + variation))
    
    return base_props

def translate_disease_description(pest_name, language="en"):
    """Translate disease description for a pest in the specified language"""
    disease_descriptions = {
        'en': {
            'Aphid': 'Small, soft-bodied insects that feed on plant sap',
            'Whitefly': 'Small, white, moth-like insects on leaf undersides',
            'Caterpillar': 'Larval stage of butterflies and moths that feed on plants',
            'Mite': 'Tiny arachnids, often red or yellow',
            'Bollworm': 'Caterpillar that feeds on cotton bolls and other fruits',
            'Stem Borer': 'Caterpillar that bores into plant stems',
            'Leafhopper': 'Small, wedge-shaped insects that jump between plants',
            'Jassid': 'Small, wedge-shaped leafhoppers',
            'Red Spider Mite': 'Tiny red mites that spin webs on plants',
            'Rice Weevil': 'Small beetle that infests stored grains'
        },
        'hi': {
            'Aphid': 'छोटे, नरम शरीर वाले कीड़े जो पौधे के रस पर भोजन करते हैं',
            'Whitefly': 'पत्ती के निचले हिस्से पर छोटे, सफेद, पतंगे जैसे कीड़े',
            'Caterpillar': 'तितलियों और पतंगों का लार्वा चरण जो पौधों पर भोजन करता है',
            'Mite': 'छोटे मकड़ी जैसे कीड़े, अक्सर लाल या पीले',
            'Bollworm': 'कैटरपिलर जो कपास के बोल और अन्य फलों पर भोजन करता है',
            'Stem Borer': 'कैटरपिलर जो पौधे के तनों में छेद करता है',
            'Leafhopper': 'छोटे, वेज-आकार के कीड़े जो पौधों के बीच कूदते हैं',
            'Jassid': 'छोटे, वेज-आकार के लीफहॉपर',
            'Red Spider Mite': 'छोटे लाल माइट्स जो पौधों पर जाला बुनते हैं',
            'Rice Weevil': 'छोटा भृंग जो संग्रहीत अनाज को संक्रमित करता है'
        },
        'te': {
            'Aphid': 'మొక్కల రసంపై ఆహారం తీసుకునే చిన్న, మృదువైన శరీరం కలిగిన కీటకాలు',
            'Whitefly': 'ఆకు దిగువ భాగాలపై చిన్న, తెల్ల, సీతాకోకచిలుక వంటి కీటకాలు',
            'Caterpillar': 'మొక్కలపై ఆహారం తీసుకునే సీతాకోకచిలుకలు మరియు పురుగుల లార్వా దశ',
            'Mite': 'చిన్న సాలెపురుగులు, తరచుగా ఎరుపు లేదా పసుపు',
            'Bollworm': 'పత్తి బోల్స్ మరియు ఇతర పండ్లపై ఆహారం తీసుకునే క్యాటర్పిలర్',
            'Stem Borer': 'మొక్కల కాండాలలోకి తొలుచుకునే క్యాటర్పిలర్',
            'Leafhopper': 'మొక్కల మధ్య దూకే చిన్న, వెడ్-ఆకారపు కీటకాలు',
            'Jassid': 'చిన్న, వెడ్-ఆకారపు లీఫ్హాపర్లు',
            'Red Spider Mite': 'మొక్కలపై జాలి వేసే చిన్న ఎరుపు మైట్లు',
            'Rice Weevil': 'భద్రపరచిన ధాన్యాన్ని సోకించే చిన్న బీటిల్'
        }
    }
    
    return disease_descriptions.get(language, disease_descriptions['en']).get(pest_name, 'General pest description')

def translate_recommended_actions(actions, language="en"):
    """Translate recommended actions to the specified language"""
    action_translations = {
        'en': {
            'Immediate treatment recommended': 'Immediate treatment recommended',
            'Monitor affected crops regularly': 'Monitor affected crops regularly',
            'Apply recommended pesticides as per label instructions': 'Apply recommended pesticides as per label instructions',
            'Use yellow sticky traps for monitoring and control': 'Use yellow sticky traps for monitoring and control',
            'Apply treatments to leaf undersides where whiteflies feed': 'Apply treatments to leaf undersides where whiteflies feed',
            'Practice good field hygiene': 'Practice good field hygiene',
            'Use integrated pest management': 'Use integrated pest management',
            'Monitor crops regularly': 'Monitor crops regularly',
            'Apply treatments at right timing': 'Apply treatments at right timing',
            'Use resistant varieties when available': 'Use resistant varieties when available'
        },
        'hi': {
            'Immediate treatment recommended': 'तुरंत उपचार की सिफारिश',
            'Monitor affected crops regularly': 'प्रभावित फसलों की नियमित निगरानी करें',
            'Apply recommended pesticides as per label instructions': 'लेबल निर्देशों के अनुसार अनुशंसित कीटनाशक लगाएं',
            'Use yellow sticky traps for monitoring and control': 'निगरानी और नियंत्रण के लिए पीले चिपचिपे जाल का उपयोग करें',
            'Apply treatments to leaf undersides where whiteflies feed': 'पत्ती के निचले हिस्से में उपचार लगाएं जहां सफेद मक्खियां भोजन करती हैं',
            'Practice good field hygiene': 'अच्छी खेत स्वच्छता का अभ्यास करें',
            'Use integrated pest management': 'एकीकृत कीट प्रबंधन का उपयोग करें',
            'Monitor crops regularly': 'फसलों की नियमित निगरानी करें',
            'Apply treatments at right timing': 'सही समय पर उपचार लगाएं',
            'Use resistant varieties when available': 'उपलब्ध होने पर प्रतिरोधी किस्में उपयोग करें'
        },
        'te': {
            'Immediate treatment recommended': 'వెంటనే చికిత్స సిఫారసు',
            'Monitor affected crops regularly': 'ప్రభావిత పంటలను నియమితంగా మానిటర్ చేయండి',
            'Apply recommended pesticides as per label instructions': 'లేబుల్ సూచనల ప్రకారం సిఫారసు చేసిన కీటకనాశకాలను వేయండి',
            'Use yellow sticky traps for monitoring and control': 'మానిటరింగ్ మరియు నియంత్రణ కోసం పసుపు అంటుకునే ట్రాప్లను ఉపయోగించండి',
            'Apply treatments to leaf undersides where whiteflies feed': 'తెల్ల ఈగలు ఆహారం తీసుకునే ఆకు దిగువ భాగాలకు చికిత్సలు వేయండి',
            'Practice good field hygiene': 'మంచి క్షేత్ర పరిశుభ్రతను అభ్యసించండి',
            'Use integrated pest management': 'సమగ్ర కీటక నిర్వహణను ఉపయోగించండి',
            'Monitor crops regularly': 'పంటలను నియమితంగా మానిటర్ చేయండి',
            'Apply treatments at right timing': 'సరైన సమయంలో చికిత్సలు వేయండి',
            'Use resistant varieties when available': 'అందుబాటులో ఉన్నప్పుడు నిరోధక రకాలను ఉపయోగించండి'
        }
    }
    
    translated_actions = []
    for action in actions:
        translated_action = action_translations.get(language, action_translations['en']).get(action, action)
        translated_actions.append(translated_action)
    return translated_actions

pest_df = load_pest_dataset()
soil_recommendations = {}
pest_recommendations = {}

# Prepare recommendations
for soil_type in df['soil_type'].unique():
    soil_data = df[df['soil_type'] == soil_type]
    
    # Get unique crops and pesticides
    crops = set()
    pesticides = set()
    
    for _, row in soil_data.iterrows():
        if pd.notna(row['recommended_crops']):
            crops.update([crop.strip() for crop in str(row['recommended_crops']).split(',')])
        if pd.notna(row['recommended_pesticides']):
            pesticides.update([pest.strip() for pest in str(row['recommended_pesticides']).split(',')])
    
    # Calculate average properties
    avg_properties = {
        'pH': soil_data['pH'].mean(),
        'nitrogen': soil_data['nitrogen'].mean(),
        'phosphorus': soil_data['phosphorus'].mean(),
        'potassium': soil_data['potassium'].mean(),
        'moisture': soil_data['moisture'].mean()
    }
    
    soil_recommendations[soil_type] = {
        'crops': list(crops),
        'pesticides': list(pesticides),
        'properties': avg_properties
    }

# Prepare pest recommendations
def prepare_pest_recommendations():
    global pest_recommendations
    
    for pest_name in pest_df['pest_name'].unique():
        # Clean pest name (remove extra spaces)
        pest_name_clean = pest_name.strip()
        pest_data = pest_df[pest_df['pest_name'] == pest_name]
        
        # Get unique crops and pesticides
        crops = set()
        pesticides = set()
        
        for _, row in pest_data.iterrows():
            if pd.notna(row['affected_crops']):
                crops.update([crop.strip() for crop in str(row['affected_crops']).split(',') if crop.strip()])
            if pd.notna(row['recommended_pesticides']):
                pesticides.update([pest.strip() for pest in str(row['recommended_pesticides']).split(',') if pest.strip()])
        
        # Get pest information
        pest_info = get_pest_info(pest_name_clean)
        
        pest_recommendations[pest_name_clean] = {
            'affected_crops': list(crops),
            'recommended_pesticides': list(pesticides),
            'pest_info': pest_info
        }

# This will be called after get_pest_info is defined

# Pydantic models
class SoilAnalysisResponse(BaseModel):
    soil_type: str
    confidence: float
    recommended_crops: List[str]
    recommended_pesticides: List[str]
    soil_properties: Dict[str, float]
    analysis_details: Dict[str, Any]

class TextAnalysisRequest(BaseModel):
    text_description: str
    language: str = "en"

class PestTextAnalysisRequest(BaseModel):
    text_description: str
    language: str = "en"

class AIChatRequest(BaseModel):
    message: str
    language: str = "en"
    conversation_history: List[Dict[str, str]] = []

class AIChatResponse(BaseModel):
    response: str
    language: str
    timestamp: str

class PestAnalysisResponse(BaseModel):
    pest_name: str
    confidence: float
    disease_description: str
    damage_symptoms: List[str]
    recommended_treatments: List[str]
    prevention_measures: List[str]
    pest_info: Dict[str, str]
    analysis_details: Dict[str, Any]

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "AI Agriculture Soil Analysis API (Simple Version)",
        "version": "1.0.0",
        "note": "This version uses rule-based analysis instead of ML model",
        "endpoints": {
            "analyze_soil": "/analyze-soil",
            "analyze_soil_text": "/analyze-soil-text",
            "analyze_pest": "/analyze-pest",
            "analyze_pest_text": "/analyze-pest-text",
            "ai_chat": "/ai-chat",
            "health": "/health",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "available_soil_types": list(soil_recommendations.keys()),
        "total_samples": len(df)
    }

@app.post("/analyze-soil", response_model=SoilAnalysisResponse)
async def analyze_soil(file: UploadFile = File(...), language: str = "en"):
    """
    Analyze soil from uploaded image (rule-based analysis)
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Simple rule-based analysis based on image characteristics
        # This is a simplified version - in reality, you'd use ML model
        soil_type, confidence = analyze_image_simple(image)
        
        # Get recommendations
        recommendations = soil_recommendations.get(soil_type, {
            'crops': ['General crops'],
            'pesticides': ['General pesticides']
        })
        
        # Generate soil properties based on detected soil type
        properties = generate_soil_properties(soil_type.lower(), 'neutral', 'normal')
        
        # Create analysis details
        analysis_details = {
            "prediction_confidence": confidence,
            "model_version": "simple-rule-based",
            "analysis_timestamp": pd.Timestamp.now().isoformat(),
            "recommended_actions": get_recommended_actions(soil_type, recommendations)
        }
        
        # Translate crop and pesticide names based on language
        translated_crops = translate_crop_names(recommendations["crops"], language)
        translated_pesticides = translate_pesticide_names(recommendations["pesticides"], language)
        
        return SoilAnalysisResponse(
            soil_type=translate_soil_type(soil_type, language),
            confidence=confidence,
            recommended_crops=translated_crops,
            recommended_pesticides=translated_pesticides,
            soil_properties=properties,
            analysis_details=analysis_details
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing soil: {str(e)}")

@app.post("/analyze-soil-text", response_model=SoilAnalysisResponse)
async def analyze_soil_text(request: TextAnalysisRequest):
    """Analyze soil from text description"""
    try:
        # Analyze the text description
        analysis = analyze_text_description(request.text_description, request.language)
        
        # Get recommendations for the detected soil type
        recommendations = soil_recommendations.get(analysis['soil_type'], {
            'crops': ['General crops'],
            'pesticides': ['General pesticides'],
            'properties': {
                'pH': 6.5,
                'nitrogen': 45.0,
                'phosphorus': 35.0,
                'potassium': 40.0,
                'moisture': 25.0
            }
        })
        
        # Create analysis details
        analysis_details = {
            "prediction_confidence": analysis['confidence'],
            "model_version": "text-analysis-v1.0",
            "analysis_timestamp": pd.Timestamp.now().isoformat(),
            "recommended_actions": get_recommended_actions(analysis['soil_type'], recommendations),
            "text_analysis": {
                "original_text": request.text_description,
                "keywords_found": [str(word) for word in request.text_description.lower().split() 
                                 if any(keyword in word for keywords in [
                                     ['red', 'black', 'sandy', 'clay', 'loam', 'peat', 'salt'],
                                     ['acid', 'alkaline', 'dry', 'wet', 'moist']
                                 ] for keyword in keywords)]
            }
        }
        
        # Translate crop and pesticide names based on language
        translated_crops = translate_crop_names(recommendations["crops"], request.language)
        translated_pesticides = translate_pesticide_names(recommendations["pesticides"], request.language)
        
        result = {
            "soil_type": translate_soil_type(analysis['soil_type'], request.language),
            "confidence": analysis['confidence'],
            "recommended_crops": translated_crops,
            "recommended_pesticides": translated_pesticides,
            "soil_properties": analysis['properties'],
            "analysis_details": analysis_details
        }
        
        return SoilAnalysisResponse(**result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing soil text: {str(e)}")

@app.post("/analyze-pest", response_model=PestAnalysisResponse)
async def analyze_pest(file: UploadFile = File(...), language: str = "en"):
    """
    Analyze pest from uploaded image (rule-based analysis)
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Simple rule-based analysis based on image characteristics
        pest_name, confidence = analyze_pest_image_simple(image)
        
        # Get recommendations
        recommendations = pest_recommendations.get(pest_name, {
            'affected_crops': ['General crops'],
            'recommended_pesticides': ['General pesticides'],
            'pest_info': get_pest_info(pest_name)
        })
        
        # Create analysis details
        analysis_details = {
            "prediction_confidence": confidence,
            "model_version": "pest-rule-based",
            "analysis_timestamp": pd.Timestamp.now().isoformat(),
            "recommended_actions": get_pest_recommended_actions(pest_name, recommendations)
        }
        
        # Translate pest name and treatments based on language
        translated_pest_name = translate_pest_name(pest_name, language)
        translated_treatments = translate_pesticide_names(recommendations["recommended_pesticides"], language)
        
        # Translate disease description and recommended actions
        translated_disease_description = translate_disease_description(pest_name, language)
        translated_actions = translate_recommended_actions(analysis_details["recommended_actions"], language)
        
        # Update analysis_details with translated actions
        analysis_details["recommended_actions"] = translated_actions
        
        return PestAnalysisResponse(
            pest_name=translated_pest_name,
            confidence=confidence,
            disease_description=translated_disease_description,
            damage_symptoms=get_damage_symptoms(pest_name, language),
            recommended_treatments=translated_treatments,
            prevention_measures=get_prevention_measures(pest_name, language),
            pest_info=recommendations["pest_info"],
            analysis_details=analysis_details
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing pest: {str(e)}")

@app.post("/analyze-pest-text", response_model=PestAnalysisResponse)
async def analyze_pest_text(request: PestTextAnalysisRequest):
    """Analyze pest from text description with language support"""
    try:
        # Analyze the text description with language support
        analysis = analyze_pest_text_description(request.text_description, request.language)
        
        # Get recommendations for the detected pest
        recommendations = pest_recommendations.get(analysis['pest_name'], {
            'affected_crops': ['General crops'],
            'recommended_pesticides': ['General pesticides'],
            'pest_info': get_pest_info(analysis['pest_name'])
        })
        
        # Create analysis details
        analysis_details = {
            "prediction_confidence": analysis['confidence'],
            "model_version": "pest-text-analysis-v1.0",
            "analysis_timestamp": pd.Timestamp.now().isoformat(),
            "recommended_actions": get_pest_recommended_actions(analysis['pest_name'], recommendations),
            "text_analysis": {
                "original_text": request.text_description,
                "keywords_found": [str(word) for word in request.text_description.lower().split() 
                                 if any(keyword in word for keywords in [
                                     ['aphid', 'leafhopper', 'caterpillar', 'whitefly', 'mite'],
                                     ['bollworm', 'borer', 'jassid', 'weevil', 'spider']
                                 ] for keyword in keywords)]
            }
        }
        
        # Translate pest name and treatments based on language
        translated_pest_name = translate_pest_name(analysis['pest_name'], request.language)
        translated_treatments = translate_pesticide_names(recommendations["recommended_pesticides"], request.language)
        
        # Translate disease description and recommended actions
        translated_disease_description = translate_disease_description(analysis['pest_name'], request.language)
        translated_actions = translate_recommended_actions(analysis_details["recommended_actions"], request.language)
        
        # Update analysis_details with translated actions
        analysis_details["recommended_actions"] = translated_actions
        
        result = {
            "pest_name": translated_pest_name,
            "confidence": analysis['confidence'],
            "disease_description": translated_disease_description,
            "damage_symptoms": get_damage_symptoms(analysis['pest_name'], request.language),
            "recommended_treatments": translated_treatments,
            "prevention_measures": get_prevention_measures(analysis['pest_name'], request.language),
            "pest_info": recommendations["pest_info"],
            "analysis_details": analysis_details
        }
        
        return PestAnalysisResponse(**result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing pest text: {str(e)}")

def get_damage_symptoms(pest_name: str, language: str = "en") -> List[str]:
    """Get specific damage symptoms for a pest in the specified language"""
    damage_symptoms = {
        'en': {
            'Aphid': [
                'Yellowing and curling of leaves',
                'Stunted plant growth',
                'Honeydew secretion on leaves',
                'Sooty mold development',
                'Distorted new growth'
            ],
            'Whitefly': [
                'Yellowing and wilting of leaves',
                'Sooty mold on leaf surfaces',
                'Leaf drop and defoliation',
                'Stunted plant growth',
                'Virus transmission symptoms'
            ],
            'Caterpillar': [
                'Holes in leaves and fruits',
                'Defoliation of plants',
                'Frass (insect waste) on leaves',
                'Boring holes in fruits',
                'Irregular feeding patterns'
            ],
            'Bollworm': [
                'Holes in cotton bolls',
                'Entry holes in fruits',
                'Reduced fruit quality',
                'Premature fruit drop',
                'Internal feeding damage'
            ],
            'Mite': [
                'Fine stippling on leaves',
                'Webbing on plant surfaces',
                'Bronzing or yellowing of leaves',
                'Leaf drop and defoliation',
                'Reduced photosynthesis'
            ],
            'Leafhopper': [
                'Yellow stippling on leaves',
                'Leaf curling and distortion',
                'Stunted plant growth',
                'Virus transmission symptoms',
                'Hopper burn (brown leaf tips)'
            ],
            'Stem Borer': [
                'Dead hearts in rice plants',
                'Holes in stems',
                'Stem breakage',
                'Reduced tillering',
                'White heads in rice'
            ],
            'Jassid': [
                'Yellowing of leaf margins',
                'Leaf curling and distortion',
                'Stunted plant growth',
                'Reduced photosynthesis',
                'Bronzing of leaves'
            ],
            'Red Spider Mite': [
                'Fine webbing on leaves',
                'Yellow stippling on leaves',
                'Leaf bronzing and drop',
                'Reduced plant vigor',
                'Hot, dry weather damage'
            ],
            'Rice Weevil': [
                'Holes in stored grains',
                'Reduced grain quality',
                'Grain weight loss',
                'Storage contamination',
                'Adult weevils in storage'
            ]
        },
        'hi': {
            'Aphid': [
                'पत्तियों का पीला पड़ना और मुड़ना',
                'पौधे की वृद्धि रुकना',
                'पत्तियों पर मधुस्राव',
                'काली फफूंद का विकास',
                'नई वृद्धि का विकृत होना'
            ],
            'Whitefly': [
                'पत्तियों का पीला पड़ना और मुरझाना',
                'पत्ती की सतह पर काली फफूंद',
                'पत्ती गिरना और पत्ती रहित होना',
                'पौधे की वृद्धि रुकना',
                'वायरस संचरण के लक्षण'
            ],
            'Caterpillar': [
                'पत्तियों और फलों में छेद',
                'पौधों का पत्ती रहित होना',
                'पत्तियों पर कीट मल',
                'फलों में छेद',
                'अनियमित भोजन पैटर्न'
            ],
            'Mite': [
                'पत्तियों पर बारीक धब्बे',
                'पौधे की सतह पर जाला',
                'पत्तियों का कांस्य या पीला होना',
                'पत्ती गिरना और पत्ती रहित होना',
                'प्रकाश संश्लेषण में कमी'
            ]
        },
        'te': {
            'Aphid': [
                'ఆకుల పసుపు రంగు మరియు ముడుచుకోవడం',
                'మొక్కల వృద్ధి ఆగిపోవడం',
                'ఆకులపై తేనెటీగల స్రవించడం',
                'నల్ల ఫంగస్ అభివృద్ధి',
                'కొత్త వృద్ధి వికృతమైనది'
            ],
            'Whitefly': [
                'ఆకుల పసుపు రంగు మరియు వాడిపోవడం',
                'ఆకు ఉపరితలంపై నల్ల ఫంగస్',
                'ఆకు రాలడం మరియు ఆకులు లేకపోవడం',
                'మొక్కల వృద్ధి ఆగిపోవడం',
                'వైరస్ ప్రసార లక్షణాలు'
            ],
            'Caterpillar': [
                'ఆకులు మరియు పండ్లలో రంధ్రాలు',
                'మొక్కల నుండి ఆకులు రాలడం',
                'ఆకులపై కీటక వ్యర్థాలు',
                'పండ్లలో రంధ్రాలు',
                'అసాధారణ ఆహార నమూనాలు'
            ],
            'Mite': [
                'ఆకులపై సూక్ష్మ చుక్కలు',
                'మొక్కల ఉపరితలంపై జాలి',
                'ఆకుల కాంస్య లేదా పసుపు రంగు',
                'ఆకు రాలడం మరియు ఆకులు లేకపోవడం',
                'కిరణజన్య సంయోగక్రియ తగ్గడం'
            ]
        }
    }
    
    default_symptoms = {
        'en': ['Visible pest damage on plants', 'Reduced plant health and vigor', 'Abnormal growth patterns', 'Leaf discoloration or distortion', 'General plant stress symptoms'],
        'hi': ['पौधों पर दिखाई देने वाला कीट नुकसान', 'पौधे के स्वास्थ्य और शक्ति में कमी', 'असामान्य वृद्धि पैटर्न', 'पत्ती का रंग बदलना या विकृत होना', 'सामान्य पौधे के तनाव के लक्षण'],
        'te': ['మొక్కలపై కనిపించే కీటక నష్టం', 'మొక్కల ఆరోగ్యం మరియు శక్తి తగ్గడం', 'అసాధారణ వృద్ధి నమూనాలు', 'ఆకు రంగు మారడం లేదా వికృతం', 'సాధారణ మొక్కల ఒత్తిడి లక్షణాలు']
    }
    
    return damage_symptoms.get(language, damage_symptoms['en']).get(pest_name, default_symptoms.get(language, default_symptoms['en']))

def get_prevention_measures(pest_name: str, language: str = "en") -> List[str]:
    """Get specific prevention measures for a pest in the specified language"""
    prevention_measures = {
        'en': {
            'Aphid': [
                'Use beneficial insects like ladybugs and lacewings',
                'Apply insecticidal soap or neem oil',
                'Remove weeds that harbor aphids',
                'Use reflective mulches to deter aphids',
                'Plant resistant crop varieties'
            ],
            'Whitefly': [
                'Use yellow sticky traps for monitoring',
                'Apply treatments to leaf undersides',
                'Use reflective mulches',
                'Introduce beneficial insects',
                'Remove heavily infested plants'
            ],
            'Caterpillar': [
                'Hand-pick caterpillars when possible',
                'Use Bt (Bacillus thuringiensis) sprays',
                'Set up pheromone traps',
                'Use row covers to protect plants',
                'Encourage natural predators'
            ],
            'Mite': [
                'Increase humidity around plants',
                'Use predatory mites for biological control',
                'Apply miticides when necessary',
                'Avoid over-fertilization',
                'Keep plants well-watered'
            ]
        },
        'hi': {
            'Aphid': [
                'लाभकारी कीड़ों का उपयोग करें जैसे लेडीबग्स और लेसविंग्स',
                'कीटनाशक साबुन या नीम तेल लगाएं',
                'ऐसे खरपतवार हटाएं जो माहू को आश्रय देते हैं',
                'माहू को रोकने के लिए चमकदार मल्च का उपयोग करें',
                'प्रतिरोधी फसल किस्में लगाएं'
            ],
            'Whitefly': [
                'निगरानी के लिए पीले चिपचिपे जाल का उपयोग करें',
                'पत्ती के निचले हिस्से में उपचार लगाएं',
                'चमकदार मल्च का उपयोग करें',
                'लाभकारी कीड़ों को शामिल करें',
                'भारी संक्रमित पौधों को हटाएं'
            ],
            'Caterpillar': [
                'जब संभव हो तो कैटरपिलर को हाथ से उठाएं',
                'बीटी (बैसिलस थुरिंजिएन्सिस) स्प्रे का उपयोग करें',
                'फेरोमोन जाल लगाएं',
                'पौधों की सुरक्षा के लिए रो कवर का उपयोग करें',
                'प्राकृतिक शिकारियों को प्रोत्साहित करें'
            ],
            'Mite': [
                'पौधों के आसपास आर्द्रता बढ़ाएं',
                'जैविक नियंत्रण के लिए शिकारी माइट्स का उपयोग करें',
                'आवश्यकता पड़ने पर माइटिसाइड लगाएं',
                'अधिक उर्वरक से बचें',
                'पौधों को अच्छी तरह पानी दें'
            ]
        },
        'te': {
            'Aphid': [
                'లేడీబగ్స్ మరియు లేస్వింగ్స్ వంటి ప్రయోజనకరమైన కీటకాలను ఉపయోగించండి',
                'కీటకనాశక సబ్బు లేదా వేప నూనె వేయండి',
                'ఆఫిడ్లకు ఆశ్రయం ఇచ్చే కలుపు మొక్కలను తొలగించండి',
                'ఆఫిడ్లను నిరోధించడానికి ప్రతిబింబించే మల్చ్ ఉపయోగించండి',
                'నిరోధక పంట రకాలను నాటండి'
            ],
            'Whitefly': [
                'మానిటరింగ్ కోసం పసుపు అంటుకునే ట్రాప్లను ఉపయోగించండి',
                'ఆకు దిగువ భాగాలకు చికిత్సలు వేయండి',
                'ప్రతిబింబించే మల్చ్ ఉపయోగించండి',
                'ప్రయోజనకరమైన కీటకాలను పరిచయం చేయండి',
                'ఎక్కువగా సోకిన మొక్కలను తొలగించండి'
            ],
            'Caterpillar': [
                'సాధ్యమైనప్పుడు క్యాటర్పిలర్లను చేతితో తీసుకోండి',
                'బీటీ (బాసిలస్ థురింజియెన్సిస్) స్ప్రేలను ఉపయోగించండి',
                'ఫెరోమోన్ ట్రాప్లను ఏర్పాటు చేయండి',
                'మొక్కలను రక్షించడానికి రో కవర్లను ఉపయోగించండి',
                'సహజ శికారులను ప్రోత్సహించండి'
            ],
            'Mite': [
                'మొక్కల చుట్టూ తేమను పెంచండి',
                'జీవ నియంత్రణ కోసం శికారి మైట్లను ఉపయోగించండి',
                'అవసరమైనప్పుడు మైటిసైడ్లను వేయండి',
                'ఎక్కువ ఎరువులను నివారించండి',
                'మొక్కలకు బాగా నీరు పెట్టండి'
            ]
        }
    }
    
    default_measures = {
        'en': ['Practice good field hygiene', 'Use integrated pest management', 'Monitor crops regularly', 'Apply treatments at right timing', 'Use resistant varieties when available'],
        'hi': ['अच्छी खेत स्वच्छता का अभ्यास करें', 'एकीकृत कीट प्रबंधन का उपयोग करें', 'फसलों की नियमित निगरानी करें', 'सही समय पर उपचार लगाएं', 'उपलब्ध होने पर प्रतिरोधी किस्में उपयोग करें'],
        'te': ['మంచి క్షేత్ర పరిశుభ్రతను అభ్యసించండి', 'సమగ్ర కీటక నిర్వహణను ఉపయోగించండి', 'పంటలను నియమితంగా మానిటర్ చేయండి', 'సరైన సమయంలో చికిత్సలు వేయండి', 'అందుబాటులో ఉన్నప్పుడు నిరోధక రకాలను ఉపయోగించండి']
    }
    
    return prevention_measures.get(language, prevention_measures['en']).get(pest_name, default_measures.get(language, default_measures['en']))

def get_pest_recommended_actions(pest_name: str, recommendations: Dict[str, Any]) -> List[str]:
    """Get recommended actions based on pest analysis"""
    actions = []
    
    # General pest management actions
    actions.append(f"Immediate treatment recommended for {pest_name}")
    actions.append("Monitor affected crops regularly")
    actions.append("Apply recommended pesticides as per label instructions")
    
    # Pest-specific actions
    if pest_name == "Aphid":
        actions.append("Use beneficial insects like ladybugs for biological control")
        actions.append("Apply insecticidal soap for organic control")
    elif pest_name == "Whitefly":
        actions.append("Use yellow sticky traps for monitoring and control")
        actions.append("Apply treatments to leaf undersides where whiteflies feed")
    elif pest_name == "Caterpillar":
        actions.append("Hand-pick caterpillars when possible")
        actions.append("Use Bt (Bacillus thuringiensis) for organic control")
    elif pest_name == "Mite":
        actions.append("Increase humidity to reduce mite reproduction")
        actions.append("Use predatory mites for biological control")
    elif pest_name == "Bollworm":
        actions.append("Use pheromone traps for monitoring")
        actions.append("Apply treatments during peak egg-laying periods")
    
    return actions

def analyze_image_simple(image):
    """Simple rule-based soil type analysis based on image characteristics"""
    # Convert to numpy array
    img_array = np.array(image)
    
    # Calculate average color
    avg_color = np.mean(img_array, axis=(0, 1))
    r, g, b = avg_color
    
    # Simple rules based on color characteristics
    if r > g and r > b and r > 150:  # Reddish
        soil_type = "Red"
        confidence = 0.85
    elif r < 100 and g < 100 and b < 100:  # Dark
        soil_type = "Black"
        confidence = 0.80
    elif r > 200 and g > 180 and b > 150:  # Light/Sandy
        soil_type = "Sandy"
        confidence = 0.75
    elif r > g and r > b and 100 < r < 150:  # Brownish
        soil_type = "Clayey"
        confidence = 0.70
    elif 100 < r < 150 and 100 < g < 150 and 100 < b < 150:  # Balanced
        soil_type = "Loamy"
        confidence = 0.75
    elif r < 120 and g < 120 and b < 120:  # Dark organic
        soil_type = "Peaty"
        confidence = 0.70
    else:  # Default
        soil_type = "Saline"
        confidence = 0.65
    
    return soil_type, confidence

def get_recommended_actions(soil_type: str, recommendations: Dict[str, Any]) -> List[str]:
    """Get recommended actions based on soil analysis"""
    actions = []
    
    # pH-based recommendations
    ph = recommendations["properties"]["pH"]
    if ph < 6.0:
        actions.append("Consider adding lime to increase pH")
    elif ph > 8.0:
        actions.append("Consider adding sulfur to decrease pH")
    
    # Nutrient-based recommendations
    nitrogen = recommendations["properties"]["nitrogen"]
    if nitrogen < 30:
        actions.append("Add nitrogen-rich fertilizers")
    elif nitrogen > 70:
        actions.append("Nitrogen levels are high, monitor plant growth")
    
    # Moisture-based recommendations
    moisture = recommendations["properties"]["moisture"]
    if moisture < 15:
        actions.append("Increase irrigation frequency")
    elif moisture > 35:
        actions.append("Improve drainage to prevent waterlogging")
    
    # Soil type specific actions
    if soil_type == "Sandy":
        actions.append("Add organic matter to improve water retention")
    elif soil_type == "Clayey":
        actions.append("Add sand or organic matter to improve drainage")
    elif soil_type == "Saline":
        actions.append("Consider soil leaching to reduce salt content")
    
    return actions

def get_pest_info(pest_name, language="en"):
    """Get detailed information about a specific pest in the specified language"""
    pest_info = {
        'Aphid': {
            'description': 'Small, soft-bodied insects that feed on plant sap',
            'damage': 'Yellowing leaves, stunted growth, honeydew secretion',
            'lifecycle': 'Rapid reproduction, multiple generations per year',
            'prevention': 'Regular monitoring, beneficial insects, resistant varieties'
        },
        'Leafhopper': {
            'description': 'Small, wedge-shaped insects that jump when disturbed',
            'damage': 'Yellowing, stippling, leaf curling, virus transmission',
            'lifecycle': 'Egg to adult in 2-4 weeks, multiple generations',
            'prevention': 'Weed control, reflective mulches, early planting'
        },
        'Caterpillar': {
            'description': 'Larval stage of butterflies and moths',
            'damage': 'Chewing damage, defoliation, fruit boring',
            'lifecycle': 'Egg, larva, pupa, adult stages',
            'prevention': 'Hand picking, Bt sprays, pheromone traps'
        },
        'Whitefly': {
            'description': 'Small, white, moth-like insects on leaf undersides',
            'damage': 'Yellowing, wilting, sooty mold, virus transmission',
            'lifecycle': 'Egg to adult in 2-3 weeks',
            'prevention': 'Yellow sticky traps, reflective mulches, beneficial insects'
        },
        'Mite': {
            'description': 'Tiny arachnids, often red or yellow',
            'damage': 'Stippling, webbing, leaf drop, reduced yield',
            'lifecycle': 'Egg to adult in 5-7 days, rapid reproduction',
            'prevention': 'Regular monitoring, miticides, predatory mites'
        },
        'Bollworm': {
            'description': 'Caterpillar that feeds on cotton bolls and other crops',
            'damage': 'Holes in fruits, reduced quality, yield loss',
            'lifecycle': 'Multiple generations, overwinters as pupa',
            'prevention': 'Bt cotton, pheromone traps, timely spraying'
        },
        'Stem Borer': {
            'description': 'Caterpillar that bores into plant stems',
            'damage': 'Dead hearts, stem breakage, reduced yield',
            'lifecycle': 'Egg to adult in 4-6 weeks',
            'prevention': 'Resistant varieties, proper timing, cultural practices'
        },
        'Jassid': {
            'description': 'Small, wedge-shaped leafhoppers',
            'damage': 'Yellowing, leaf curling, reduced photosynthesis',
            'lifecycle': 'Egg to adult in 2-3 weeks',
            'prevention': 'Weed control, reflective mulches, early detection'
        },
        'Red Spider Mite': {
            'description': 'Tiny red mites that spin webs',
            'damage': 'Stippling, webbing, leaf drop, reduced yield',
            'lifecycle': 'Rapid reproduction in hot, dry conditions',
            'prevention': 'Humidity control, predatory mites, miticides'
        },
        'Rice Weevil': {
            'description': 'Small beetle that infests stored grains',
            'damage': 'Holes in grains, reduced quality, storage loss',
            'lifecycle': 'Egg to adult in 4-6 weeks',
            'prevention': 'Proper storage, fumigation, temperature control'
        }
    }
    
    return pest_info.get(pest_name, {
        'description': 'Agricultural pest affecting crops',
        'damage': 'Various types of crop damage',
        'lifecycle': 'Multiple life stages',
        'prevention': 'Integrated pest management practices'
    })

# Initialize pest recommendations after get_pest_info is defined
prepare_pest_recommendations()
print(f"✅ Pest recommendations loaded: {len(pest_recommendations)} pests")

def analyze_pest_image_simple(image):
    """Simple rule-based pest identification based on image characteristics"""
    # Convert to numpy array
    img_array = np.array(image)
    
    # Calculate average color
    avg_color = np.mean(img_array, axis=(0, 1))
    r, g, b = avg_color
    
    # Simple rules based on color characteristics
    if r > 200 and g > 200 and b > 200:  # Very light/white
        pest_name = "Whitefly"
        confidence = 0.75
    elif r > g and r > b and r > 150:  # Reddish
        pest_name = "Red Spider Mite"
        confidence = 0.70
    elif g > r and g > b and g > 150:  # Greenish
        pest_name = "Aphid"
        confidence = 0.65
    elif r > 100 and g > 100 and b < 100:  # Yellowish
        pest_name = "Jassid"
        confidence = 0.60
    elif r < 100 and g < 100 and b < 100:  # Dark
        pest_name = "Rice Weevil"
        confidence = 0.55
    else:  # Default
        pest_name = "Caterpillar"
        confidence = 0.50
    
    return pest_name, confidence

def analyze_pest_text_description(text: str, language: str = "en") -> Dict[str, Any]:
    """Analyze text description to determine pest type with language support"""
    text_lower = text.lower()
    
    # Language-specific keyword mappings for pest types
    if language in ["hi", "hi-IN"]:  # Hindi
        pest_keywords = {
            'Aphid': ['माहू', 'हरा', 'रस', 'मधु', 'नरम', 'छोटा', 'aphid', 'green', 'sap'],
            'Leafhopper': ['पत्ती कूदने वाला', 'कूदना', 'पीला', 'चित्ती', 'leafhopper', 'jump', 'yellow'],
            'Caterpillar': ['कैटरपिलर', 'कीड़ा', 'चबाना', 'पत्ती खाना', 'caterpillar', 'worm', 'chewing'],
            'Whitefly': ['सफेद मक्खी', 'सफेद', 'मक्खी', 'नीचे', 'काला', 'whitefly', 'white', 'fly'],
            'Mite': ['कीट', 'छोटा', 'जाला', 'लाल', 'पीला', 'mite', 'tiny', 'web'],
            'Bollworm': ['बोलवर्म', 'बोल', 'कपास', 'फल', 'छेद', 'bollworm', 'boll', 'cotton'],
            'Stem Borer': ['तना छेदक', 'छेदक', 'तना', 'मृत हृदय', 'tunnel', 'stem borer', 'borer'],
            'Jassid': ['जैसिड', 'पीला', 'पत्ती', 'मुड़ना', 'jassid', 'yellow', 'leaf'],
            'Red Spider Mite': ['लाल मकड़ी', 'मकड़ी कीट', 'जाला', 'लाल', 'red spider', 'spider mite'],
            'Rice Weevil': ['चावल का भृंग', 'भृंग', 'अनाज', 'भंडार', 'rice weevil', 'weevil', 'grain']
        }
    elif language in ["te", "te-IN"]:  # Telugu
        pest_keywords = {
            'Aphid': ['ఆఫిడ్', 'ఆకుపచ్చ', 'రసం', 'తేనె', 'మృదువైన', 'చిన్న', 'aphid', 'green', 'sap'],
            'Leafhopper': ['ఆకు దూకేది', 'దూకడం', 'పసుపు', 'చుక్కలు', 'leafhopper', 'jump', 'yellow'],
            'Caterpillar': ['క్యాటర్పిలర్', 'పురుగు', 'తినడం', 'ఆకు తినడం', 'caterpillar', 'worm', 'chewing'],
            'Whitefly': ['తెల్ల ఈగ', 'తెల్ల', 'ఈగ', 'క్రింద', 'నల్ల', 'whitefly', 'white', 'fly'],
            'Mite': ['కీటకం', 'చిన్న', 'జాలి', 'ఎరుపు', 'పసుపు', 'mite', 'tiny', 'web'],
            'Bollworm': ['బోల్వర్మ్', 'బోల్', 'పత్తి', 'పండు', 'రంధ్రం', 'bollworm', 'boll', 'cotton'],
            'Stem Borer': ['కాండం తొలుచుక', 'తొలుచుక', 'కాండం', 'చనిపోయిన గుండె', 'tunnel', 'stem borer', 'borer'],
            'Jassid': ['జాసిడ్', 'పసుపు', 'ఆకు', 'ముడుచుకోవడం', 'jassid', 'yellow', 'leaf'],
            'Red Spider Mite': ['ఎరుపు సాలెపురుగు', 'సాలెపురుగు కీటకం', 'జాలి', 'ఎరుపు', 'red spider', 'spider mite'],
            'Rice Weevil': ['వరి బీటిల్', 'బీటిల్', 'ధాన్యం', 'భద్రపరచడం', 'rice weevil', 'weevil', 'grain']
        }
    else:  # English (default)
        pest_keywords = {
            'Aphid': ['aphid', 'green', 'sap', 'honeydew', 'soft', 'small'],
            'Leafhopper': ['leafhopper', 'jump', 'wedge', 'yellow', 'stippling'],
            'Caterpillar': ['caterpillar', 'worm', 'chewing', 'defoliation', 'larva'],
            'Whitefly': ['whitefly', 'white', 'fly', 'underside', 'sooty'],
            'Mite': ['mite', 'tiny', 'web', 'stippling', 'red', 'yellow'],
            'Bollworm': ['bollworm', 'boll', 'cotton', 'fruit', 'hole'],
            'Stem Borer': ['stem borer', 'borer', 'stem', 'dead heart', 'tunnel'],
            'Jassid': ['jassid', 'yellow', 'wedge', 'leaf', 'curl'],
            'Red Spider Mite': ['red spider', 'spider mite', 'web', 'red', 'tiny'],
            'Rice Weevil': ['rice weevil', 'weevil', 'grain', 'storage', 'beetle']
        }
    
    # Determine pest type based on keywords
    pest_scores = {}
    for pest_type, keywords in pest_keywords.items():
        score = sum(1 for keyword in keywords if keyword in text_lower)
        if score > 0:
            pest_scores[pest_type] = score
    
    # Get the most likely pest type
    if pest_scores:
        detected_pest = max(pest_scores, key=pest_scores.get)
        confidence = min(0.9, 0.6 + (max(pest_scores.values()) * 0.1))
    else:
        detected_pest = random.choice(list(pest_keywords.keys()))
        confidence = 0.5
    
    return {
        'pest_name': detected_pest,
        'confidence': confidence
    }

def analyze_text_description(text: str, language: str = "en") -> Dict[str, Any]:
    """Analyze text description to determine soil type and properties"""
    text_lower = text.lower()
    
    # Language-specific keyword mappings
    if language in ["hi", "hi-IN"]:  # Hindi
        soil_keywords = {
            'red': ['लाल', 'लाली', 'लाल रंग', 'लाल मिट्टी', 'लाल रेतीली'],
            'black': ['काली', 'काली मिट्टी', 'काली रेतीली', 'काली रंग'],
            'sandy': ['रेतीली', 'रेत', 'रेत की मिट्टी', 'बालू', 'सूखी'],
            'clayey': ['चिकनी', 'चिकनी मिट्टी', 'मिट्टी', 'भारी'],
            'loamy': ['दोमट', 'दोमट मिट्टी', 'अच्छी मिट्टी', 'उपजाऊ'],
            'peaty': ['पीट', 'पीट मिट्टी', 'जैविक', 'अम्लीय'],
            'saline': ['नमकीन', 'खारी', 'समुद्री', 'नमक वाली']
        }
        ph_keywords = {
            'acidic': ['अम्लीय', 'खट्टी', 'कम पीएच'],
            'alkaline': ['क्षारीय', 'मीठी', 'उच्च पीएच'],
            'neutral': ['तटस्थ', 'सामान्य पीएच', 'संतुलित']
        }
        moisture_keywords = {
            'dry': ['सूखी', 'शुष्क', 'प्यासी', 'सूखा'],
            'wet': ['गीली', 'नम', 'पानी वाली', 'भीगी'],
            'normal': ['सामान्य', 'ठीक', 'अच्छी नमी']
        }
    elif language in ["te", "te-IN"]:  # Telugu
        soil_keywords = {
            'red': ['ఎరుపు', 'ఎరుపు రంగు', 'ఎరుపు నేల', 'ఎరుపు ఇసుక'],
            'black': ['నలుపు', 'నలుపు నేల', 'నలుపు రంగు', 'కాలి నేల'],
            'sandy': ['ఇసుక', 'ఇసుక నేల', 'ఇసుక రకం', 'ఎడారి'],
            'clayey': ['మట్టి', 'మట్టి నేల', 'భారీ నేల', 'అతుకుతున్న'],
            'loamy': ['దోమట్', 'దోమట్ నేల', 'మంచి నేల', 'ఫలవంతమైన'],
            'peaty': ['పీట్', 'పీట్ నేల', 'జీవ', 'ఆమ్ల'],
            'saline': ['ఉప్పు', 'ఉప్పు నేల', 'సముద్ర', 'ఖార']
        }
        ph_keywords = {
            'acidic': ['ఆమ్ల', 'పుల్లని', 'తక్కువ pH'],
            'alkaline': ['క్షార', 'మధుర', 'ఎక్కువ pH'],
            'neutral': ['తటస్థ', 'సాధారణ pH', 'సమతుల్య']
        }
        moisture_keywords = {
            'dry': ['ఎండిన', 'పొడి', 'ఎండ', 'నీరు లేని'],
            'wet': ['తడి', 'ఆర్ద్ర', 'నీటి', 'భిజమైన'],
            'normal': ['సాధారణ', 'అలాగే', 'మంచి తేమ']
        }
    else:  # English (default)
        soil_keywords = {
            'red': ['red', 'reddish', 'iron', 'oxide', 'tropical'],
            'black': ['black', 'dark', 'fertile', 'rich', 'organic'],
            'sandy': ['sandy', 'sand', 'drainage', 'dry', 'coarse'],
            'clayey': ['clay', 'clayey', 'sticky', 'heavy', 'dense'],
            'loamy': ['loam', 'loamy', 'balanced', 'good', 'ideal'],
            'peaty': ['peat', 'peaty', 'organic', 'acidic', 'bog'],
            'saline': ['salt', 'saline', 'salty', 'coastal', 'brackish']
        }
        ph_keywords = {
            'acidic': ['acid', 'acidic', 'low ph', 'sour'],
            'alkaline': ['alkaline', 'basic', 'high ph', 'sweet'],
            'neutral': ['neutral', 'balanced ph', 'normal']
        }
        moisture_keywords = {
            'dry': ['dry', 'arid', 'drought', 'parched'],
            'wet': ['wet', 'moist', 'waterlogged', 'damp'],
            'normal': ['normal', 'adequate', 'sufficient']
    }
    
    # Determine soil type based on keywords
    soil_scores = {}
    for soil_type, keywords in soil_keywords.items():
        score = sum(1 for keyword in keywords if keyword in text_lower)
        if score > 0:
            soil_scores[soil_type] = score
    
    # Get the most likely soil type
    if soil_scores:
        detected_soil_type = max(soil_scores, key=soil_scores.get).capitalize()
        confidence = min(0.9, 0.6 + (max(soil_scores.values()) * 0.1))
    else:
        detected_soil_type = random.choice(list(soil_keywords.keys())).capitalize()
        confidence = 0.5
    
    # Determine pH level
    ph_scores = {}
    for ph_level, keywords in ph_keywords.items():
        score = sum(1 for keyword in keywords if keyword in text_lower)
        if score > 0:
            ph_scores[ph_level] = score
    
    if ph_scores:
        detected_ph = max(ph_scores, key=ph_scores.get)
    else:
        detected_ph = 'neutral'
    
    # Determine moisture level
    moisture_scores = {}
    for moisture_level, keywords in moisture_keywords.items():
        score = sum(1 for keyword in keywords if keyword in text_lower)
        if score > 0:
            moisture_scores[moisture_level] = score
    
    if moisture_scores:
        detected_moisture = max(moisture_scores, key=moisture_scores.get)
    else:
        detected_moisture = 'normal'
    
    # Generate soil properties based on detected soil type and characteristics
    properties = generate_soil_properties(detected_soil_type.lower(), detected_ph, detected_moisture)
    
    return {
        'soil_type': detected_soil_type,
        'confidence': confidence,
        'properties': properties
    }

@app.get("/soil-types")
async def get_soil_types():
    """Get available soil types"""
    return {
        "soil_types": list(soil_recommendations.keys()),
        "count": len(soil_recommendations)
    }

@app.get("/crop-recommendations/{soil_type}")
async def get_crop_recommendations(soil_type: str):
    """Get crop recommendations for a specific soil type"""
    # Convert to proper case (first letter uppercase, rest lowercase)
    soil_type = soil_type.capitalize()
    
    if soil_type not in soil_recommendations:
        available_types = list(soil_recommendations.keys())
        raise HTTPException(
            status_code=404, 
            detail=f"Soil type '{soil_type}' not found. Available types: {available_types}"
        )
    
    recommendations = soil_recommendations[soil_type]
    return {
        "soil_type": soil_type,
        "recommended_crops": recommendations["crops"],
        "recommended_pesticides": recommendations["pesticides"],
        "soil_properties": recommendations["properties"]
    }

@app.get("/dataset-stats")
async def get_dataset_stats():
    """Get dataset statistics"""
    # Convert numpy types to Python native types for JSON serialization
    soil_type_counts = df['soil_type'].value_counts()
    
    stats = {
        "total_samples": int(len(df)),
        "soil_type_distribution": {str(k): int(v) for k, v in soil_type_counts.items()},
        "average_properties": {
            "pH": float(df['pH'].mean()),
            "nitrogen": float(df['nitrogen'].mean()),
            "phosphorus": float(df['phosphorus'].mean()),
            "potassium": float(df['potassium'].mean()),
            "moisture": float(df['moisture'].mean())
        },
        "property_ranges": {
            "pH": {"min": float(df['pH'].min()), "max": float(df['pH'].max())},
            "nitrogen": {"min": float(df['nitrogen'].min()), "max": float(df['nitrogen'].max())},
            "phosphorus": {"min": float(df['phosphorus'].min()), "max": float(df['phosphorus'].max())},
            "potassium": {"min": float(df['potassium'].min()), "max": float(df['potassium'].max())},
            "moisture": {"min": float(df['moisture'].min()), "max": float(df['moisture'].max())}
        }
    }
    
    return stats

# AI Chat functionality
def get_language_prompt(language: str) -> str:
    """Get language-specific system prompt for AI"""
    prompts = {
        'en': "You are an AI Agriculture Assistant. Help farmers with soil analysis, pest detection, crop recommendations, and farming advice. Be helpful, accurate, and encouraging. Keep responses concise but informative.",
        'hi': "आप एक AI कृषि सहायक हैं। किसानों की मिट्टी विश्लेषण, कीट पहचान, फसल सिफारिशें और खेती सलाह में मदद करें। सहायक, सटीक और प्रोत्साहित करने वाले बनें। जवाब संक्षिप्त लेकिन जानकारीपूर्ण रखें।",
        'te': "మీరు ఒక AI వ్యవసాయ సహాయకుడు. రైతులకు నేల విశ్లేషణ, కీటక గుర్తింపు, పంట సిఫారసులు మరియు వ్యవసాయ సలహాలతో సహాయపడండి. సహాయకరమైన, ఖచ్చితమైన మరియు ప్రోత్సాహకరమైనవిగా ఉండండి. సమాధానాలను సంక్షిప్తంగా కానీ సమాచారప్రదంగా ఉంచండి."
    }
    return prompts.get(language, prompts['en'])

async def get_ai_response(message: str, language: str, conversation_history: List[Dict[str, str]]) -> str:
    """Get AI response from OpenRouter API"""
    try:
        # Prepare messages for the API
        messages = [
            {
                "role": "system",
                "content": get_language_prompt(language)
            }
        ]
        
        # Add conversation history
        for msg in conversation_history[-10:]:  # Keep last 10 messages for context
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        
        # Add current message
        messages.append({
            "role": "user",
            "content": message
        })
        
        # Make API call to OpenRouter
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}",
                "Content-Type": "application/json",
                "HTTP-Referer": os.getenv('SITE_URL', 'http://localhost:8080'),
                "X-Title": os.getenv('SITE_NAME', 'AI Agriculture Assistant'),
            },
            data=json.dumps({
                "model": "openai/gpt-oss-20b:free",
                "messages": messages,
                "max_tokens": 500,
                "temperature": 0.7
            }),
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            return data['choices'][0]['message']['content'].strip()
        else:
            print(f"OpenRouter API error: {response.status_code} - {response.text}")
            return get_fallback_response(message, language)
            
    except Exception as e:
        print(f"Error calling OpenRouter API: {str(e)}")
        return get_fallback_response(message, language)

def get_fallback_response(message: str, language: str) -> str:
    """Fallback response when API is unavailable"""
    fallback_responses = {
        'en': {
            'soil': "I can help you analyze your soil! Upload a soil image or describe your soil characteristics, and I'll provide detailed analysis including soil type, pH levels, nutrient content, and crop recommendations.",
            'pest': "I can identify pests and diseases in your crops! Upload an image of the affected plant or describe the symptoms, and I'll help you identify the pest, suggest treatments, and provide prevention measures.",
            'crop': "I can recommend the best crops for your soil type and climate! Based on your soil analysis, I can suggest suitable crops, planting schedules, and care instructions for optimal yield.",
            'default': "I'm here to help with all your agriculture needs! I can assist with soil analysis, pest detection, crop recommendations, weather advice, and farming best practices. What specific area would you like to explore?"
        },
        'hi': {
            'soil': "मैं आपकी मिट्टी का विश्लेषण करने में मदद कर सकता हूं! मिट्टी की छवि अपलोड करें या अपनी मिट्टी की विशेषताओं का वर्णन करें, और मैं मिट्टी के प्रकार, pH स्तर, पोषक तत्व सामग्री और फसल सिफारिशों सहित विस्तृत विश्लेषण प्रदान करूंगा।",
            'pest': "मैं आपकी फसलों में कीटों और रोगों की पहचान कर सकता हूं! प्रभावित पौधे की छवि अपलोड करें या लक्षणों का वर्णन करें, और मैं कीट की पहचान करने, उपचार सुझाने और निवारक उपाय प्रदान करने में मदद करूंगा।",
            'crop': "मैं आपकी मिट्टी के प्रकार और जलवायु के लिए सबसे अच्छी फसलों की सिफारिश कर सकता हूं! आपके मिट्टी विश्लेषण के आधार पर, मैं उपयुक्त फसलें, रोपण कार्यक्रम और इष्टतम उपज के लिए देखभाल निर्देश सुझा सकता हूं।",
            'default': "मैं आपकी सभी कृषि आवश्यकताओं में मदद के लिए यहां हूं! मैं मिट्टी विश्लेषण, कीट पहचान, फसल सिफारिशें, मौसम सलाह और खेती के सर्वोत्तम तरीकों में सहायता कर सकता हूं। आप किस विशिष्ट क्षेत्र का पता लगाना चाहते हैं?"
        },
        'te': {
            'soil': "నేను మీ నేలను విశ్లేషించడంలో సహాయపడగలను! నేల చిత్రాన్ని అప్లోడ్ చేయండి లేదా మీ నేల లక్షణాలను వివరించండి, మరియు నేను నేల రకం, pH స్థాయిలు, పోషకాల కంటెంట్ మరియు పంట సిఫారసులతో సహా వివరణాత్మక విశ్లేషణను అందిస్తాను.",
            'pest': "నేను మీ పంటలలో కీటకాలు మరియు వ్యాధులను గుర్తించగలను! ప్రభావిత మొక్క యొక్క చిత్రాన్ని అప్లోడ్ చేయండి లేదా లక్షణాలను వివరించండి, మరియు నేను కీటకాన్ని గుర్తించడం, చికిత్సలను సూచించడం మరియు నివారణ చర్యలను అందించడంలో సహాయపడతాను.",
            'crop': "నేను మీ నేల రకం మరియు వాతావరణానికి ఉత్తమ పంటలను సిఫారసు చేయగలను! మీ నేల విశ్లేషణ ఆధారంగా, నేను అనుకూల పంటలు, నాటడం షెడ్యూల్ మరియు సరైన దిగుబడి కోసం సంరక్షణ సూచనలను సూచించగలను.",
            'default': "నేను మీ అన్ని వ్యవసాయ అవసరాలకు సహాయం చేయడానికి ఇక్కడ ఉన్నాను! నేను నేల విశ్లేషణ, కీటక గుర్తింపు, పంట సిఫారసులు, వాతావరణ సలహా మరియు వ్యవసాయ ఉత్తమ పద్ధతులలో సహాయపడగలను. మీరు ఏ నిర్దిష్ట ప్రాంతాన్ని అన్వేషించాలనుకుంటున్నారు?"
        }
    }
    
    lang_responses = fallback_responses.get(language, fallback_responses['en'])
    message_lower = message.lower()
    
    if any(word in message_lower for word in ['soil', 'मिट्टी', 'నేల']):
        return lang_responses['soil']
    elif any(word in message_lower for word in ['pest', 'कीट', 'కీటకం']):
        return lang_responses['pest']
    elif any(word in message_lower for word in ['crop', 'फसल', 'పంట']):
        return lang_responses['crop']
    else:
        return lang_responses['default']

@app.post("/ai-chat", response_model=AIChatResponse)
async def ai_chat(request: AIChatRequest):
    """AI Chat endpoint with multi-language support"""
    try:
        # Get AI response
        ai_response = await get_ai_response(
            request.message, 
            request.language, 
            request.conversation_history
        )
        
        return AIChatResponse(
            response=ai_response,
            language=request.language,
            timestamp=pd.Timestamp.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat request: {str(e)}")

# Pest recommendations already initialized above

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
