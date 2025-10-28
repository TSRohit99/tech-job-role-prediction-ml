import { NextResponse } from 'next/server';
import * as ort from 'onnxruntime-node';
import path from 'path';
import fs from 'fs';

// Type definitions
interface ModelMetadata {
  input_shape: number[];
  job_roles: string[];
  original_features: string[];
}

interface FeatureObject {
  [key: string]: number;
}

interface Prediction {
  role: string;
  confidence: number;
}

interface PredictionResponse {
  predictions: Prediction[];
  topLabel: number;
  featureCount: number;
  success: boolean;
}

interface ErrorResponse {
  error: string;
  details: string;
  success: boolean;
}

interface HealthCheckResponse {
  status: string;
  inputShape: number[];
  jobRoles: string[];
  modelInputNames: readonly string[];
  modelOutputNames: readonly string[];
  originalFeatures: string[];
}

// Load model and metadata at startup
const modelPath = path.join(process.cwd(), 'public', 'model', 'job_role_predictor.onnx');
const metadataPath = path.join(process.cwd(), 'public', 'model', 'model_metadata.json');

let session: ort.InferenceSession | null = null;
let metadata: ModelMetadata | null = null;

async function loadModel(): Promise<{ session: ort.InferenceSession; metadata: ModelMetadata }> {
  if (!session || !metadata) {
    try {
      // Read model as buffer
      const modelBuffer = fs.readFileSync(modelPath);
      
      session = await ort.InferenceSession.create(modelBuffer);
      
      const metadataFile = fs.readFileSync(metadataPath, 'utf8');
      metadata = JSON.parse(metadataFile) as ModelMetadata;

    } catch (error) {
      console.error('Error loading model:', error);
      throw error;
    }
  }
  return { session, metadata };
}

// Feature engineering function (replicates Python logic)
function applyFeatureEngineering(inputFeatures: number[], originalFeatures: string[]): number[] {
  // Create object for easy access
  const featureObj: FeatureObject = {};
  originalFeatures.forEach((feature, index) => {
    featureObj[feature] = inputFeatures[index];
  });

  // Calculate domain aggregates
  const webDevSkills = ['JavaScript', 'HTML_CSS', 'React', 'NodeJS']
    .reduce((sum, skill) => sum + (featureObj[skill] || 0), 0);
  
  const cloudInfraSkills = ['AWS', 'Docker', 'Kubernetes', 'Linux', 'CI_CD']
    .reduce((sum, skill) => sum + (featureObj[skill] || 0), 0);
  
  const dataScienceSkills = ['Python', 'SQL', 'Pandas', 'TensorFlow', 'Tableau']
    .reduce((sum, skill) => sum + (featureObj[skill] || 0), 0);
  
  const backendSkills = ['Python', 'Java', 'SQL', 'Django', 'Spring', 'REST_API']
    .reduce((sum, skill) => sum + (featureObj[skill] || 0), 0);

  // Interaction features
  const pythonSQLInteraction = featureObj['Python'] * featureObj['SQL'];
  const cloudDockerInteraction = featureObj['AWS'] * featureObj['Docker'];

  // Calculated features
  const totalSkills = inputFeatures.reduce((sum, val) => sum + val, 0);
  
  // Skill specialization (variance)
  const mean = totalSkills / inputFeatures.length;
  const variance = inputFeatures.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / inputFeatures.length;

  // Build final feature array in the same order as training
  const engineeredFeatures: number[] = [
    // Original 20 features
    featureObj.Python || 0,
    featureObj.Java || 0,
    featureObj.JavaScript || 0,
    featureObj.SQL || 0,
    featureObj.Bash || 0,
    featureObj.HTML_CSS || 0,
    featureObj.React || 0,
    featureObj.NodeJS || 0,
    featureObj.Django || 0,
    featureObj.Spring || 0,
    featureObj.AWS || 0,
    featureObj.Docker || 0,
    featureObj.Kubernetes || 0,
    featureObj.Linux || 0,
    featureObj.CI_CD || 0,
    featureObj.Pandas || 0,
    featureObj.TensorFlow || 0,
    featureObj.Tableau || 0,
    featureObj.Git || 0,
    featureObj.REST_API || 0,
    
    // Engineered features
    webDevSkills,
    cloudInfraSkills,
    dataScienceSkills,
    backendSkills,
    pythonSQLInteraction,
    cloudDockerInteraction,
    totalSkills,
    variance
  ];

  return engineeredFeatures;
}

// Manual scaling function (since we can't use the Python scaler directly)
function manualScaleFeatures(features: number[]): number[] {
  // Use StandardScaler-like normalization (z-score)
  const mean = features.reduce((sum, val) => sum + val, 0) / features.length;
  const variance = features.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / features.length;
  const std = Math.sqrt(variance) || 1; // Prevent division by zero
  
  const scaled = features.map(val => (val - mean) / std);
  
  // Clean any NaN or Infinity values
  const cleanedScaled = scaled.map(val => {
    if (isNaN(val) || !isFinite(val)) {
      console.warn('Invalid value detected, replacing with 0:', val);
      return 0;
    }
    return val;
  });
  
  return cleanedScaled;
}

export async function POST(request: Request): Promise<NextResponse<PredictionResponse | ErrorResponse>> {
  try {
    const { session, metadata } = await loadModel();
    const body = await request.json();
    const { features } = body;

    // Validate input
    if (!features || !Array.isArray(features) || features.length !== 20) {
      return NextResponse.json(
        { error: 'Invalid input. Expected 20 features.', details: '', success: false },
        { status: 400 }
      );
    }

    // Apply feature engineering
    const engineeredFeatures = applyFeatureEngineering(features, metadata.original_features);

    // Apply scaling
    const scaledFeatures = manualScaleFeatures(engineeredFeatures);
    
    // Verify no invalid values
    const hasInvalidValues = scaledFeatures.some(val => isNaN(val) || !isFinite(val));
    if (hasInvalidValues) {
      throw new Error('Scaled features contain invalid values (NaN or Infinity)');
    }
    
    // Create Float32Array
    const inputArray = Float32Array.from(scaledFeatures);

    // Create tensor - onnxruntime-node specific
    const dims: number[] = [1, scaledFeatures.length];
    const tensor = new ort.Tensor('float32', inputArray, dims);
    
    // Get input name
    const inputName = session.inputNames[0];
    
    // Prepare feeds
    const feeds: Record<string, ort.Tensor> = {};
    feeds[inputName] = tensor;
    
    // Run inference
    const results = await session.run(feeds);
    
    // Get both outputs
    const labelOutput = results['label'];
    const probabilitiesOutput = results['probabilities'];
    
    // Use probabilities for confidence scores
    const probabilitiesArray = Array.from(probabilitiesOutput.data as Float32Array);
    
    // Get top 3 predictions
    const predictions: Prediction[] = probabilitiesArray
      .map((confidence, index) => ({
        role: metadata.job_roles[index],
        confidence: Math.max(0, Math.min(1, confidence))
      }))
      .filter(pred => pred.confidence > 0.01)
      .sort((a, b) => b.confidence - a.confidence)
      .slice(0, 3);

    // Normalize confidence scores to sum to 1
    const totalConfidence = predictions.reduce((sum, pred) => sum + pred.confidence, 0);
    if (totalConfidence > 0) {
      predictions.forEach(pred => {
        pred.confidence = parseFloat((pred.confidence / totalConfidence).toFixed(4));
      });
    }

    // Also get the top predicted label for reference
    const topLabel = (labelOutput.data as BigInt64Array)[0];

    return NextResponse.json({ 
      predictions,
      topLabel: Number(topLabel),
      featureCount: engineeredFeatures.length,
      success: true
    });
    
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : 'Unknown error';
    const errorStack = error instanceof Error ? error.stack : '';
    
    console.error('❌ Prediction error:', errorMessage);
    console.error('Error stack:', errorStack);
    
    return NextResponse.json(
      { 
        error: 'Prediction failed',
        details: errorMessage,
        success: false
      },
      { status: 500 }
    );
  }
}

// GET endpoint for health check
export async function GET(): Promise<NextResponse<HealthCheckResponse | ErrorResponse>> {
  try {
    const { session, metadata } = await loadModel();
    return NextResponse.json({ 
      status: 'Model loaded successfully',
      inputShape: metadata.input_shape,
      jobRoles: metadata.job_roles,
      modelInputNames: session.inputNames,
      modelOutputNames: session.outputNames,
      originalFeatures: metadata.original_features
    });
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : 'Unknown error';
    
    return NextResponse.json(
      { error: 'Model not loaded', details: errorMessage, success: false },
      { status: 500 }
    );
  }
}