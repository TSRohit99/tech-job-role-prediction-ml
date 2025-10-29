'use client';

import React, { useState, useEffect } from 'react';
import * as ort from 'onnxruntime-web';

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

export default function Home() {
  const skills: string[] = [
    'Python','Java','JavaScript','SQL','Bash',
    'HTML_CSS','React','NodeJS','Django','Spring',
    'AWS','Docker','Kubernetes','Linux','CI_CD',
    'Pandas','TensorFlow','Tableau','Git','REST_API'
  ];

  const [selectedSkills, setSelectedSkills] = useState<FeatureObject>({});
  const [predictions, setPredictions] = useState<Prediction[] | null>(null);
  const [metadata, setMetadata] = useState<ModelMetadata | null>(null);
  const [session, setSession] = useState<ort.InferenceSession | null>(null);
  const [loadingModel, setLoadingModel] = useState<boolean>(true);
  const [loadingPredict, setLoadingPredict] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // load model + metadata once
  useEffect(() => {
    async function init() {
      try {
        // configure wasm path if needed
        ort.env.wasm.wasmPaths = '/onnxruntime-web/'; // adjust if you host WASM files here
        ort.env.wasm.numThreads = 1; // single thread for compatibility

        const session = await ort.InferenceSession.create('/model/job_role_predictor.onnx');
        const metadataResp = await fetch('/model/model_metadata.json');
        const metadata: ModelMetadata = await metadataResp.json();

        setSession(session);
        setMetadata(metadata);
        setLoadingModel(false);
      } catch (err) {
        console.error('Model load error:', err);
        setError('Failed to load model');
        setLoadingModel(false);
      }
    }

    init();
  }, []);

  const handleSkillToggle = (skill: string): void => {
    setSelectedSkills(prev => ({
      ...prev,
      [skill]: prev[skill] === 1 ? 0 : 1
    }));
  };

  const applyFeatureEngineering = (inputFeatures: number[], originalFeatures: string[]): number[] => {
    const featureObj: FeatureObject = {};
    originalFeatures.forEach((feature, idx) => { featureObj[feature] = inputFeatures[idx]; });

    const webDevSkills = ['JavaScript','HTML_CSS','React','NodeJS']
      .reduce((sum, s) => sum + (featureObj[s] || 0), 0);
    const cloudInfraSkills = ['AWS','Docker','Kubernetes','Linux','CI_CD']
      .reduce((sum, s) => sum + (featureObj[s] || 0), 0);
    const dataScienceSkills = ['Python','SQL','Pandas','TensorFlow','Tableau']
      .reduce((sum, s) => sum + (featureObj[s] || 0), 0);
    const backendSkills = ['Python','Java','SQL','Django','Spring','REST_API']
      .reduce((sum, s) => sum + (featureObj[s] || 0), 0);

    const pythonSQLInteraction = (featureObj['Python'] || 0) * (featureObj['SQL'] || 0);
    const cloudDockerInteraction = (featureObj['AWS'] || 0) * (featureObj['Docker'] || 0);

    const totalSkills = inputFeatures.reduce((sum, v) => sum + v, 0);
    const mean = totalSkills / inputFeatures.length;
    const variance = inputFeatures.reduce((sum, v) => sum + Math.pow(v - mean, 2), 0) / inputFeatures.length;

    const engineered: number[] = [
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
      webDevSkills,
      cloudInfraSkills,
      dataScienceSkills,
      backendSkills,
      pythonSQLInteraction,
      cloudDockerInteraction,
      totalSkills,
      variance
    ];

    return engineered;
  };

  const manualScaleFeatures = (features: number[]): number[] => {
    const mean = features.reduce((sum, v) => sum + v, 0) / features.length;
    const variance = features.reduce((sum, v) => sum + Math.pow(v - mean, 2), 0) / features.length;
    const std = Math.sqrt(variance) || 1;
    return features.map(v => {
      const scaled = (v - mean) / std;
      return isNaN(scaled) || !isFinite(scaled) ? 0 : scaled;
    });
  };

  const handlePredict = async (): Promise<void> => {
    if (!session || !metadata) {
      setError('Model not ready');
      return;
    }

    setLoadingPredict(true);
    setError(null);
    setPredictions(null);

    try {
      const features = skills.map(skill => selectedSkills[skill] === 1 ? 1 : 0);
      if (features.length !== metadata.original_features.length) {
        throw new Error('Feature vector length mismatch');
      }

      const engineered = applyFeatureEngineering(features, metadata.original_features);
      const scaled = manualScaleFeatures(engineered);

      const inputTensor = new ort.Tensor('float32', Float32Array.from(scaled), [1, scaled.length]);
      const feeds: Record<string, ort.Tensor> = {};
      feeds[session.inputNames[0]] = inputTensor;

      const results = await session.run(feeds);
      const probabilities = results['probabilities'].data as Float32Array;
      const probsArray = Array.from(probabilities);

      const rawPreds: Prediction[] = probsArray.map((conf, idx) => ({
        role: metadata.job_roles[idx],
        confidence: Math.max(0, Math.min(1, conf))
      })).filter(p => p.confidence > 0.01)
        .sort((a,b) => b.confidence - a.confidence)
        .slice(0, 3);

      const totalConf = rawPreds.reduce((sum, p) => sum + p.confidence, 0);
      const normalized = rawPreds.map(p => ({ role: p.role, confidence: parseFloat((p.confidence / (totalConf || 1)).toFixed(4)) }));

      setPredictions(normalized);
    } catch (err) {
      console.error('Prediction error', err);
      setError((err as Error).message || 'Prediction failed');
    } finally {
      setLoadingPredict(false);
    }
  };

  const getSelectedCount = (): number => Object.values(selectedSkills).filter(v => v === 1).length;

  if (loadingModel) {
    return (
      <>
        <style>{`
          @keyframes spin {
            from { transform: rotate(0deg); }
            to { transform: rotate(360deg); }
          }
        `}</style>
        
        <div style={{
          height: '100vh',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          gap: '20px',
          background: 'white'
        }}>
          <div style={{
            width: '40px',
            height: '40px',
            border: '3px solid #f3f3f3',
            borderTop: '3px solid black',
            borderRadius: '50%',
            animation: 'spin 1s linear infinite'
          }} />
          <div style={{
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: '8px'
          }}>
            <h2 style={{ 
              margin: 0,
              fontSize: '1.5rem',
              fontWeight: 'bold'
            }}>
              Loading Model
            </h2>
            <p style={{
              margin: 0,
              color: '#666',
              fontSize: '0.9rem'
            }}>
              Please wait while we initialize the AI model...
            </p>
          </div>
        </div>
      </>
    );
  }
  
  

  return (
    <>
    <style>
      {`
        body {
          margin: 0;
          padding: 0;
        }
      `}
    </style>
    
    {/* Fixed Navbar */}
    <nav style={{
      position: 'fixed',
      top: 0,
      left: 0,
      right: 0,
      backgroundColor: 'white',
      borderBottom: '2px solid #e0e0e0',
      padding: '15px 20px',
      zIndex: 1000,
      boxShadow: '0 2px 4px rgba(0,0,0,0.1)'
    }}>
      <div style={{
        maxWidth: '800px',
        margin: '0 auto',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center'
      }}>
        <h1 style={{ 
          fontSize: '1.5rem', 
          margin: 0,
          fontWeight: 'bold'
        }}>
          Tech Job Role Predictor
        </h1>
        <div style={{ color: '#666', fontSize: '0.9rem' }}>
          {getSelectedCount()} skills selected
        </div>
      </div>
    </nav>

    <div style={{ 
      maxWidth: '800px', 
      margin: '0 auto', 
      padding: '20px',
      minHeight: '100vh',
      paddingBottom: '80px'
    }}>
      {/* Spacer for fixed navbar */}
      <div style={{ height: '80px' }} />

      {/* Results - Moved to top */}
      {predictions && (
        <div style={{
          border: '2px solid #e0e0e0',
          borderRadius: '10px',
          padding: '25px',
          backgroundColor: '#f9f9f9',
          marginBottom: '30px'
        }}>
          <h2 style={{ 
            textAlign: 'center', 
            marginTop: 0,
            marginBottom: '25px',
            fontSize: '1.5rem',
            color: '#333'
          }}>
            🎯 Your Top Job Role Matches
          </h2>
          
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            {predictions.map((pred, index) => (
              <div
                key={pred.role}
                style={{
                  padding: '18px',
                  border: '2px solid ' + (index === 0 ? 'black' : '#e0e0e0'),
                  borderRadius: '8px',
                  backgroundColor: 'white',
                  position: 'relative'
                }}
              >
                <div style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  marginBottom: '10px'
                }}>
                  <h3 style={{ 
                    margin: 0,
                    fontSize: '1.1rem',
                    color: index === 0 ? 'black' : '#333',
                    fontWeight: index === 0 ? 'bold' : '600'
                  }}>
                    {index === 0 && '🏆 '}{pred.role}
                  </h3>
                  <span style={{
                    fontSize: '1rem',
                    fontWeight: 'bold',
                    color: 'black'
                  }}>
                    {(pred.confidence * 100).toFixed(1)}%
                  </span>
                </div>
                
                <div style={{
                  height: '8px',
                  backgroundColor: '#e0e0e0',
                  borderRadius: '5px',
                  overflow: 'hidden'
                }}>
                  <div style={{
                    height: '100%',
                    backgroundColor: index === 0 ? 'black' : '#666',
                    width: `${pred.confidence * 100}%`,
                    transition: 'width 0.3s ease'
                  }} />
                </div>
                
                {index === 0 && (
                  <div style={{
                    position: 'absolute',
                    top: '-10px',
                    right: '15px',
                    backgroundColor: 'black',
                    color: 'white',
                    padding: '4px 10px',
                    fontSize: '0.75rem',
                    fontWeight: 'bold',
                    borderRadius: '3px'
                  }}>
                    BEST MATCH
                  </div>
                )}
              </div>
            ))}
          </div>
          
          <div style={{
            marginTop: '15px',
            textAlign: 'center',
            color: '#666',
            fontSize: '0.85rem'
          }}>
            Based on your {getSelectedCount()} selected skills
          </div>
        </div>
      )}

      {error && (
        <div style={{
          padding: '15px',
          border: '2px solid #ff4444',
          backgroundColor: '#ffe6e6',
          color: '#cc0000',
          borderRadius: '5px',
          marginBottom: '20px',
          textAlign: 'center',
          fontSize: '0.9rem'
        }}>
          Error: {error}
        </div>
      )}

      {/* Skills Section */}
      <div style={{ marginBottom: '30px' }}>
        <div style={{ 
          display: 'flex', 
          justifyContent: 'space-between',
          alignItems: 'center',
          marginBottom: '20px'
        }}>
          <h2 style={{ margin: 0, fontSize: '1.3rem' }}>Select Your Skills</h2>
          <button
            onClick={() => setSelectedSkills({})}
            style={{
              padding: '8px 16px',
              border: '1px solid #ccc',
              background: 'white',
              color: '#666',
              cursor: 'pointer',
              borderRadius: '5px',
              fontSize: '0.9rem'
            }}
          >
            Clear All
          </button>
        </div>
        
        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fill, minmax(160px, 1fr))',
          gap: '12px',
          marginBottom: '30px'
        }}>
          {skills.map(skill => (
            <div
              key={skill}
              onClick={() => handleSkillToggle(skill)}
              style={{
                padding: '12px 16px',
                border: `2px solid ${selectedSkills[skill] ? 'black' : '#e0e0e0'}`,
                backgroundColor: 'white',
                color: 'black',
                cursor: 'pointer',
                borderRadius: '8px',
                transition: 'all 0.2s',
                display: 'flex',
                alignItems: 'center',
                gap: '10px',
                fontSize: '0.9rem',
                fontWeight: '500'
              }}
            >
              <div style={{
                width: '18px',
                height: '18px',
                borderRadius: '50%',
                border: '2px solid ' + (selectedSkills[skill] ? 'black' : '#ccc'),
                backgroundColor: selectedSkills[skill] ? 'black' : 'white',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                flexShrink: 0,
                transition: 'all 0.2s'
              }}>
                {selectedSkills[skill] && (
                  <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
                    <path d="M2 5L4 7L8 3" stroke="white" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
                  </svg>
                )}
              </div>
              {skill.replace('_', ' / ')}
            </div>
          ))}
        </div>

        {/* Predict Button with Loading State */}
        <div style={{ textAlign: 'center' }}>
          <button
            onClick={handlePredict}
            disabled={loadingPredict || getSelectedCount() === 0}
            style={{
              padding: '14px 40px',
              fontSize: '1rem',
              border: 'none',
              background: loadingPredict || getSelectedCount() === 0 ? '#ccc' : 'black',
              color: 'white',
              cursor: loadingPredict || getSelectedCount() === 0 ? 'not-allowed' : 'pointer',
              fontWeight: 'bold',
              borderRadius: '8px',
              transition: 'all 0.2s',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: '8px',
              margin: '0 auto',
              minWidth: '200px'
            }}
          >
            {loadingPredict ? (
              <>
                <div style={{
                  width: '16px',
                  height: '16px',
                  border: '2px solid transparent',
                  borderTop: '2px solid white',
                  borderRadius: '50%',
                  animation: 'spin 1s linear infinite'
                }} />
                Analyzing Skills...
              </>
            ) : (
              'Get Role Suggestions'
            )}
          </button>
        </div>
      </div>
    </div>

    {/* Footer Section */}
    <footer style={{
  borderTop: '1px solid #eaeaea',
  padding: '20px',
  textAlign: 'center',
  marginTop: '2rem',
  color: '#666'
}}>
  Developed by <a 
    href="https://github.com/TSRohit99/tech-job-role-prediction-ml/" 
    target="_blank" 
    rel="noopener noreferrer"
    style={{ 
      color: '#000',
      textDecoration: 'none',
      fontWeight: 'bold'
    }}
  >
    RNA
  </a> | All rights reserved
</footer>

    <style jsx>{`
      @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
      }
    `}</style>
  </>
      


  );
}
