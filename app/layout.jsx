export const metadata = {
  title: 'Tech Job Role Predictor',
  description: 'Predict your ideal job role based on your tech skills',
}

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body style={{ 
        margin: 0, 
        padding: 0, 
        backgroundColor: 'white', 
        color: 'black',
        fontFamily: 'Arial, sans-serif'
      }}>
        {children}
      </body>
    </html>
  )
}