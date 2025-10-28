'use client';
import axios from 'axios';
import { useState, CSSProperties } from 'react';

interface Prediction {
  role: string;
  confidence: number;
}

interface SelectedSkills {
  [key: string]: number;
}

const skills: string[] = [
  'Python', 'Java', 'JavaScript', 'SQL', 'Bash',
  'HTML_CSS', 'React', 'NodeJS', 'Django', 'Spring',
  'AWS', 'Docker', 'Kubernetes', 'Linux', 'CI_CD',
  'Pandas', 'TensorFlow', 'Tableau', 'Git', 'REST_API'
];

export default function Home() {
  const [selectedSkills, setSelectedSkills] = useState<SelectedSkills>({});
  const [predictions, setPredictions] = useState<Prediction[] | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const handleSkillToggle = (skill: string): void => {
    setSelectedSkills(prev => ({
      ...prev,
      [skill]: prev[skill] ? 0 : 1
    }));
  };

  const handlePredict = async (): Promise<void> => {
    setLoading(true);
    setError(null);
    setPredictions(null);

    try {
      // Prepare features array in correct order
      const features = skills.map(skill => selectedSkills[skill] || 0);
      
      const response = await axios.post('https://tech-job-role-prediction-ml.vercel.app/api/predict', {
        features,
      });

      if (!response.status || response.status !== 200) {
        throw new Error('Prediction failed');
      }



      const data = await response.data;
      console.log(data)
      setPredictions(data.predictions);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred');
    } finally {
      setLoading(false);
    }
  };

  const getSelectedCount = (): number => {
    return Object.values(selectedSkills).filter(val => val === 1).length;
  };

  const handleGithubRedirect = (): void => {
    window.open('https://github.com/tsrohit99/tech-job-role-prediction-ml', '_blank');
  };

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
              disabled={loading || getSelectedCount() === 0}
              style={{
                padding: '14px 40px',
                fontSize: '1rem',
                border: 'none',
                background: loading || getSelectedCount() === 0 ? '#ccc' : 'black',
                color: 'white',
                cursor: loading || getSelectedCount() === 0 ? 'not-allowed' : 'pointer',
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
              {loading ? (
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
      <footer 
        onClick={handleGithubRedirect}
        style={{
          position: 'fixed',
          bottom: 0,
          left: 0,
          right: 0,
          backgroundColor: 'white',
          borderTop: '2px solid #e0e0e0',
          padding: '15px 20px',
          textAlign: 'center',
          cursor: 'pointer',
          transition: 'all 0.2s',
          zIndex: 1000
        }}
        onMouseEnter={(e) => {
          e.currentTarget.style.backgroundColor = '#f9f9f9';
        }}
        onMouseLeave={(e) => {
          e.currentTarget.style.backgroundColor = 'white';
        }}
      >
        <div style={{
          maxWidth: '800px',
          margin: '0 auto',
          display: 'flex',
          justifyContent: 'center',
          alignItems: 'center',
          gap: '8px',
          fontSize: '0.9rem',
          color: '#666'
        }}>
          <span>Developed by</span>
          <span style={{ 
            fontWeight: 'bold', 
            color: 'black',
            textDecoration: 'underline'
          }}>
            RNA
          </span>
          <span>|</span>
          <span>All rights reserved</span>
        </div>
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